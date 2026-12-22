"""Truth-only founder identity evaluation: copy-count strata and continuity assertions.

Copy counts. c[f, l] is the number of sampled homologues that carry true founder haplotype f at marker l (both
homologues of a sample count). A truth allele falls in the stratum absent (c = 0), single (c = 1) or multi
(c >= 2); under the founder evaluation's one-to-one component matching each stratum reports its correct, wrong
and missing alleles (missing: uncalled, an unmatched truth founder or an uncovered marker). Absent ancestry has no
sampled copy; single-copy ancestry has one, which the data may or may not resolve; neither is a recoverability
claim.

Continuity. The truth markers are cut into a fixed grid of windows of IDENTITY_WINDOW_MARKERS consecutive markers
(independent of every panel). A panel row's label in a window is the truth founder its calls match: at least
LABEL_MIN_CALLS calls, the best founder's mismatches at most 5% of the calls or one (whichever is larger), and every
other founder at least LABEL_MARGIN mismatches worse; otherwise the window is unlabelled for that row (no call,
too few calls, or founders locally indistinguishable there). Within a component, a row ASSERTS continuity between
each two consecutive windows it labels: correct when the labels agree, wrong (an identity switch) otherwise; direct
when the windows are adjacent, gap-spanning when unlabelled windows lie between them. An assertion's interval is
(centre marker of the first window, centre marker of the second] in bp on the truth grid. A correct assertion's
stratum is the founder's copy class in the poorer of its two windows; a wrong assertion's is the departing
founder's class in the second window (absent there: the row could not have continued with it). A window's copy
class is that of the floor of its median copy count.

Coverage. A truth founder's eligible windows are those where it is represented (median copy count >= 1) and at least
COVERAGE_MIN_DISTANCE markers from every other founder; two consecutive eligible windows at most COVERAGE_MAX_GAP
windows apart are covered when one row labels the founder in both and no other founder between them.

Flags (identity diagnostics of the panel's row paths, export.identity): an assertion is flagged when a flag of its
row lies in its interval (the flag's position: the first marker of the block right of its junction). Flagged
assertions are counted separately, never as errors avoided; covered pairs are also reported without flagged
assertions (a consumer that drops flagged continuity). Splitting rows or dropping assertions can raise the share of
correct assertions without raising coverage, so the counts are read together, not as one score.

Set-valued identity is reported separately by identity_set_counts. A labelled window contains every founder
within LABEL_MARGIN mismatches of the best, under the same call-count and best-error cutoffs. Consecutive
labelled windows assert continuity correctly when their sets intersect. Set coverage requires median copy
count >= 1, without a founder-distance cutoff, and one row containing the founder at both endpoints and in
every labelled window between them. All released single-label counts above retain their definitions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.errors import InputError
from ..core.kernels import kernel
from ..core.positions import insertion_indices
from .parameters import (
    COVERAGE_MAX_GAP,
    COVERAGE_MIN_DISTANCE,
    IDENTITY_WINDOW_MARKERS,
    LABEL_ERROR_FRACTION,
    LABEL_MARGIN,
    LABEL_MIN_CALLS,
    LABEL_MIN_ERRORS,
)

STRATA = ("absent", "single", "multi")


@dataclass(frozen=True)
class IdentityTruth:
    """Precomputed truth-grid tables shared across all founder stages of a contig."""

    haplotypes: np.ndarray
    signed_haplotypes: np.ndarray | None
    positions: np.ndarray
    windows: int
    marker_window: np.ndarray
    centre: np.ndarray
    window_class: np.ndarray
    eligible: np.ndarray
    pair_gap: np.ndarray


def prepare_identity_truth(truth, counts) -> IdentityTruth:
    """Precompute per-window truth medians, founder distances and eligibility once per contig."""
    haplotypes = np.asarray(truth["haplotypes"])
    positions = np.asarray(truth["positions"])
    counts = np.asarray(counts)
    founders, markers = haplotypes.shape
    windows = (markers + IDENTITY_WINDOW_MARKERS - 1) // IDENTITY_WINDOW_MARKERS
    marker_window = np.arange(markers, dtype=np.int64) // IDENTITY_WINDOW_MARKERS
    starts = np.arange(windows, dtype=np.int64) * IDENTITY_WINDOW_MARKERS
    stops = np.minimum(starts + IDENTITY_WINDOW_MARKERS, markers)
    centre = positions[starts + (stops - starts) // 2] if windows else np.empty(0, dtype=np.int64)

    median = np.zeros((founders, windows), dtype=np.float64)
    full_w = markers // IDENTITY_WINDOW_MARKERS
    full_end = full_w * IDENTITY_WINDOW_MARKERS
    if full_w and founders:
        median[:, :full_w] = np.median(
            counts[:, :full_end].reshape(founders, full_w, IDENTITY_WINDOW_MARKERS), axis=2
        )
    if full_w < windows and founders:
        median[:, full_w] = np.median(counts[:, full_end:], axis=1)

    is_binary = haplotypes.size == 0 or (int(haplotypes.min()) >= 0 and int(haplotypes.max()) <= 1)
    signed_haplotypes = (2 * haplotypes.astype(np.int8) - 1).astype(np.float32) if is_binary else None

    distance = np.full((founders, windows), np.inf, dtype=np.float64)
    if founders > 1 and windows:
        diag = np.arange(founders)
        if signed_haplotypes is not None:
            if full_w:
                # Tile the truth-only F x F distance products as well as the K x F panel products.
                byte_width = 4 * founders * (IDENTITY_WINDOW_MARKERS + founders)
                tile = max(1, _MISMATCH_CHUNK_BYTES // byte_width)
                by_window = signed_haplotypes[:, :full_end].reshape(founders, full_w, IDENTITY_WINDOW_MARKERS)
                for start in range(0, full_w, tile):
                    stop = min(full_w, start + tile)
                    blocks = np.ascontiguousarray(by_window[:, start:stop].transpose(1, 0, 2))
                    pw = np.matmul(blocks, blocks.transpose(0, 2, 1))
                    np.rint(pw, out=pw)
                    np.subtract(float(IDENTITY_WINDOW_MARKERS), pw, out=pw)
                    pw *= 0.5
                    pw[:, diag, diag] = np.inf
                    distance[:, start:stop] = pw.min(axis=2).T
                    del blocks, pw
            if full_w < windows:
                tail = signed_haplotypes[:, full_end:]
                tail_w = float(tail.shape[1])
                pw = (tail_w - np.rint(tail @ tail.T)) * 0.5
                pw[diag, diag] = np.inf
                distance[:, full_w] = pw.min(axis=1)
        else:
            for w in range(windows):
                part = slice(w * IDENTITY_WINDOW_MARKERS, min(markers, (w + 1) * IDENTITY_WINDOW_MARKERS))
                block = haplotypes[:, part]
                pairwise = (block[:, None, :] != block[None, :, :]).sum(axis=2).astype(float)
                np.fill_diagonal(pairwise, np.inf)
                distance[:, w] = pairwise.min(axis=1)

    window_class = np.minimum(np.floor(median), 2).astype(np.int64)
    eligible = (median >= 1) & (distance >= COVERAGE_MIN_DISTANCE)
    set_eligible = median >= 1
    pair_gap = np.zeros((founders, windows), dtype=np.int32)
    for founder in range(founders):
        chosen = np.flatnonzero(set_eligible[founder])
        gaps = np.diff(chosen)
        keep = gaps <= COVERAGE_MAX_GAP
        pair_gap[founder, chosen[1:][keep]] = gaps[keep]

    return IdentityTruth(
        haplotypes=haplotypes,
        signed_haplotypes=signed_haplotypes,
        positions=positions,
        windows=windows,
        marker_window=marker_window,
        centre=centre,
        window_class=window_class,
        eligible=eligible,
        pair_gap=pair_gap,
    )


def copy_counts(painting, positions, founders: int, *, absent: np.ndarray | None = None) -> np.ndarray:
    """int32 [F, L]: sampled homologues carrying founder f, from marker-index intervals.

    ``absent`` (optional bool [F, L]): founder haplotype cells inside a structural deletion carried by that founder;
    those alleles are never sequenced and receive copy count 0 so strata agree with ``represented_ancestry``.
    """
    n_sites = len(positions)
    starts = np.asarray(painting.start, dtype=np.int64)
    ends = np.asarray(painting.end, dtype=np.int64)
    change = np.zeros((founders, n_sites + 1), np.int32)
    for haplotype in (np.asarray(painting.hap1), np.asarray(painting.hap2)):
        keep = (haplotype >= 0) & (haplotype < founders)
        if np.any(keep):
            h_k = haplotype[keep]
            np.add.at(change, (h_k, np.clip(starts[keep], 0, n_sites)), 1)
            np.add.at(change, (h_k, np.clip(ends[keep], 0, n_sites)), -1)
    np.cumsum(change, axis=1, out=change)
    counts = change[:, :-1]
    if absent is not None:
        mask = np.asarray(absent, dtype=bool)
        if mask.shape != counts.shape:
            raise InputError("founder absent mask has the wrong axes")
        counts[mask] = 0
    return counts


def _checked_columns(panels, positions):
    """Standalone callers need the same subset check as the full founder-stage evaluation."""
    from .founders import panel_columns

    columns = panel_columns(panels, positions)
    for (sites, _), index in zip(panels, columns, strict=True):
        if np.any(index >= len(positions)) or not np.array_equal(positions[index], sites):
            raise InputError("founder panel sites are not a subset of truth positions")
    return columns


def stratum_counts(panels, matches, truth, counts, *, columns=None) -> dict:
    """Per copy stratum: truth alleles, correct and wrong calls of the one-to-one matched rows, and missing."""
    positions = np.asarray(truth["positions"])
    if columns is None:
        columns = _checked_columns(panels, positions)
    haplotypes = truth["haplotypes"]
    classes = np.minimum(counts, 2)
    result = {
        name: dict(truth_alleles=int(np.count_nonzero(classes == i)), correct=0, wrong=0)
        for i, name in enumerate(STRATA)
    }
    matched: dict[int, list[tuple[int, int]]] = {}
    for match in matches:
        matched.setdefault(match["component"], []).append((match["predicted_row"], match["truth_founder"]))
    for component, (sites, calls) in enumerate(panels):
        if len(sites) == 0:
            continue
        index = columns[component]
        for row, founder in matched.get(component, ()):
            call = np.asarray(calls[row])
            correct = call == haplotypes[founder, index]
            wrong = (call >= 0) & ~correct
            stratum = classes[founder, index]
            for i, name in enumerate(STRATA):
                result[name]["correct"] += int(np.count_nonzero(correct & (stratum == i)))
                result[name]["wrong"] += int(np.count_nonzero(wrong & (stratum == i)))
    for values in result.values():
        values["missing"] = values["truth_alleles"] - values["correct"] - values["wrong"]
    return result


_MISMATCH_CHUNK_BYTES = 16 << 20  # transient scratch budget per kept-window chunk in _component_window_mismatches


@kernel(
    overloads="i8[2]:?, i64[1]:?, i8[2]:?, i64[1]:?, i64[1]:?, i32[2], i32[3]",
    cache=True, nogil=True,
)
def _component_mismatches_direct(calls, index, haplotypes, starts, stops, n_counts, mismatches):
    """Direct int8 mismatch counting for small-window or non-binary components without float32/copy overhead (F256)."""
    n_rows = calls.shape[0]
    founders = haplotypes.shape[0]
    n_kept = starts.shape[0]
    for w in range(n_kept):
        s = starts[w]
        e = stops[w]
        for row in range(n_rows):
            cnt = np.int32(0)
            for p in range(s, e):
                if calls[row, p] >= 0:
                    cnt += np.int32(1)
            n_counts[row, w] = cnt
            if cnt == 0:
                for f in range(founders):
                    mismatches[row, f, w] = np.int32(0)
                continue
            for f in range(founders):
                mm = np.int32(0)
                for p in range(s, e):
                    c = calls[row, p]
                    if c >= 0 and c != haplotypes[f, index[p]]:
                        mm += np.int32(1)
                mismatches[row, f, w] = mm


@kernel(
    overloads=(
        "i64[1]:?, i32[2]:?, i32[3]:?, i8[2]:?, i32[2]:?, i32[2]:?, "
        "b, b, i64[1], b[2], b[2], i64[1], i64[1], b[2]"
    ),
    cache=True, nogil=True,
)
def _score_identity_batch(
    occ_w,
    n_counts,
    mm,
    window_class,
    single_gap,
    pair_gap,
    do_single,
    do_set,
    bucket_counts,
    cov_single,
    cov_single_unflagged,
    size_counts,
    set_counts,
    covered,
):
    """Fused single- and set-identity scoring across all rows of one component batch (F256, zero per-row NumPy dispatch)."""
    n_rows = n_counts.shape[0]
    founders = mm.shape[1]
    n_occ = occ_w.shape[0]
    labelled_single_total = np.int64(0)
    lab_w = np.empty(n_occ, dtype=np.int64)
    lab_f = np.empty(n_occ, dtype=np.int32)
    set_pos = np.empty(n_occ, dtype=np.int64)
    set_win = np.empty(n_occ, dtype=np.int64)
    best_arr = np.empty(n_occ, dtype=np.int32)
    ok_arr = np.empty(n_occ, dtype=np.bool_)
    active_f = np.empty(founders, dtype=np.int32)
    min_calls = np.int32(LABEL_MIN_CALLS)
    margin = np.int32(LABEL_MARGIN)
    min_err_f = float(LABEL_MIN_ERRORS)
    err_frac = float(LABEL_ERROR_FRACTION)
    max_gap = np.int64(COVERAGE_MAX_GAP)

    for row in range(n_rows):
        n_lab_single = 0
        n_lab_set = 0
        for wi in range(n_occ):
            cnt = n_counts[row, wi]
            b_val = mm[row, 0, wi]
            b_idx = np.int32(0)
            s_val = np.int32(0x7FFFFFFF)
            for f in range(1, founders):
                v = mm[row, f, wi]
                if v < b_val:
                    s_val = b_val
                    b_val = v
                    b_idx = np.int32(f)
                elif v < s_val:
                    s_val = v
            max_err = err_frac * float(cnt)
            if min_err_f > max_err:
                max_err = min_err_f
            base_ok = cnt >= min_calls and float(b_val) <= max_err
            best_arr[wi] = b_val
            ok_arr[wi] = base_ok
            if do_single and base_ok and (founders == 1 or (s_val - b_val) >= margin):
                lab_w[n_lab_single] = occ_w[wi]
                lab_f[n_lab_single] = b_idx
                n_lab_single += 1
            if do_set:
                if base_ok:
                    thresh = b_val + margin
                    sz = np.int64(0)
                    for f in range(founders):
                        if mm[row, f, wi] < thresh:
                            sz += 1
                    size_counts[sz] += 1
                    if sz > 0:
                        set_pos[n_lab_set] = wi
                        set_win[n_lab_set] = occ_w[wi]
                        n_lab_set += 1
                else:
                    size_counts[0] += 1

        if do_single:
            labelled_single_total += n_lab_single
            if n_lab_single >= 2:
                for i in range(n_lab_single - 1):
                    w1 = lab_w[i]
                    w2 = lab_w[i + 1]
                    f1 = lab_f[i]
                    f2 = lab_f[i + 1]
                    good = f1 == f2
                    wc2 = np.int64(window_class[f1, w2])
                    if good:
                        wc1 = np.int64(window_class[f1, w1])
                        st = wc1 if wc1 < wc2 else wc2
                    else:
                        st = wc2
                    is_gap = 1 if (w2 - w1) != 1 else 0
                    bucket_counts[(is_gap * 2 + (0 if good else 1)) * 3 + st] += 1
                for i in range(n_lab_single - 1):
                    w1 = lab_w[i]
                    f1 = lab_f[i]
                    for j in range(i + 1, n_lab_single):
                        w2 = lab_w[j]
                        gap = w2 - w1
                        if gap > max_gap or lab_f[j] != f1:
                            break
                        if single_gap[f1, w2] == gap:
                            cov_single[f1, w2] = True
                            cov_single_unflagged[f1, w2] = True

        if do_set and n_lab_set >= 2:
            for i in range(n_lab_set - 1):
                u = set_pos[i]
                v = set_pos[i + 1]
                tu = best_arr[u] + margin
                tv = best_arr[v] + margin
                right = False
                for f in range(founders):
                    if mm[row, f, u] < tu and mm[row, f, v] < tv:
                        right = True
                        break
                direct = (set_win[i + 1] - set_win[i]) == 1
                if direct:
                    if right:
                        set_counts[0] += 1
                    else:
                        set_counts[1] += 1
                else:
                    if right:
                        set_counts[2] += 1
                    else:
                        set_counts[3] += 1
            for i in range(n_lab_set - 1):
                w1 = set_win[i]
                u = set_pos[i]
                tu = best_arr[u] + margin
                n_act = 0
                for f in range(founders):
                    if mm[row, f, u] < tu:
                        active_f[n_act] = np.int32(f)
                        n_act += 1
                for j in range(i + 1, n_lab_set):
                    w2 = set_win[j]
                    gap = w2 - w1
                    if gap > max_gap or n_act == 0:
                        break
                    v = set_pos[j]
                    tv = best_arr[v] + margin
                    write = 0
                    for a_idx in range(n_act):
                        f = active_f[a_idx]
                        if mm[row, f, v] < tv:
                            active_f[write] = f
                            write += 1
                            if pair_gap[f, w2] == gap:
                                covered[f, w2] = True
                    n_act = write

    return labelled_single_total


def _component_window_mismatches(
    calls: np.ndarray, index: np.ndarray, window: np.ndarray, prepared: IdentityTruth
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (active_windows [W_act], called_counts [K, W_act], mismatches [K, F, W_act]) for one component.

    Only windows with at least LABEL_MIN_CALLS component sites are evaluated; windows with fewer sites can never
    reach LABEL_MIN_CALLS called alleles for any row.
    """
    n_rows = len(calls)
    founders = len(prepared.haplotypes)
    if n_rows == 0 or len(index) == 0 or founders == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((n_rows, 0), dtype=np.int32),
            np.empty((n_rows, founders, 0), dtype=np.int32),
        )
    is_sorted = len(window) <= 1 or bool(np.all(window[1:] >= window[:-1]))
    if is_sorted:
        changes = np.flatnonzero(window[1:] != window[:-1]) + 1
        starts = np.r_[0, changes]
        stops = np.r_[changes, len(window)]
        lengths = stops - starts
        keep = lengths >= LABEL_MIN_CALLS
        if not np.any(keep):
            return (
                np.empty(0, dtype=np.int64),
                np.empty((n_rows, 0), dtype=np.int32),
                np.empty((n_rows, founders, 0), dtype=np.int32),
            )
        starts = starts[keep]
        stops = stops[keep]
        lengths = lengths[keep]
        occ_w = window[starts]
        n_kept = len(occ_w)
        is_binary = (
            prepared.signed_haplotypes is not None
            and (calls.size == 0 or (int(calls.min()) >= -1 and int(calls.max()) <= 1))
        )
        if not is_binary and calls.dtype == np.int8 and prepared.haplotypes.dtype == np.int8:
            n_counts = np.empty((n_rows, n_kept), dtype=np.int32)
            mismatches = np.empty((n_rows, founders, n_kept), dtype=np.int32)
            _component_mismatches_direct(
                np.ascontiguousarray(calls, dtype=np.int8),
                np.ascontiguousarray(index, dtype=np.int64),
                np.ascontiguousarray(prepared.haplotypes, dtype=np.int8),
                np.ascontiguousarray(starts, dtype=np.int64),
                np.ascontiguousarray(stops, dtype=np.int64),
                n_counts,
                mismatches,
            )
            return occ_w, n_counts, mismatches
        if is_binary:
            assert prepared.signed_haplotypes is not None
            n_counts = np.empty((n_rows, n_kept), dtype=np.int32)
            mismatches = np.empty((n_rows, founders, n_kept), dtype=np.int32)
            w_size = IDENTITY_WINDOW_MARKERS
            chunk_bytes = max(1, int(_MISMATCH_CHUNK_BYTES))
            site_bytes = max(1, n_rows * 9 + founders * 4)
            max_sites = max(w_size, chunk_bytes // site_bytes)
            max_windows = max(1, chunk_bytes // max(1, 4 * n_rows * founders))
            w0 = 0
            while w0 < n_kept:
                limit_pos = int(starts[w0]) + max_sites
                w1 = w0 + int(np.searchsorted(stops[w0:w0 + max_windows], limit_pos, side="right"))
                w1 = max(w0 + 1, min(n_kept, w0 + max_windows, w1))
                base = int(starts[w0])
                end = int(stops[w1 - 1])
                rel_starts = starts[w0:w1] - base
                rel_stops = stops[w0:w1] - base
                rel_lengths = lengths[w0:w1]
                c_calls = calls[:, base:end]
                called = c_calls >= 0
                cs = np.empty((n_rows, end - base + 1), dtype=np.int32)
                cs[:, 0] = 0
                np.cumsum(called, axis=1, out=cs[:, 1:])
                chunk_counts = cs[:, rel_stops] - cs[:, rel_starts]
                n_counts[:, w0:w1] = chunk_counts
                signed_call = np.where(called, 2 * c_calls.astype(np.int8) - 1, 0).astype(np.float32)
                axes = index[base:end]
                if int(axes[-1] - axes[0]) == len(axes) - 1 and np.all(axes[1:] > axes[:-1]):
                    st_idx = prepared.signed_haplotypes[:, axes[0]:axes[-1] + 1]
                else:
                    st_idx = prepared.signed_haplotypes[:, axes]
                full_mask = rel_lengths == w_size
                full_idx = np.flatnonzero(full_mask)
                if len(full_idx):
                    if len(full_idx) == 1 or bool(np.all(rel_starts[full_idx[1:]] == rel_stops[full_idx[:-1]])):
                        s0 = int(rel_starts[full_idx[0]])
                        e0 = int(rel_stops[full_idx[-1]])
                        nf = len(full_idx)
                        sc_b = signed_call[:, s0:e0].reshape(n_rows, nf, w_size).transpose(1, 0, 2)
                        st_b = st_idx[:, s0:e0].reshape(founders, nf, w_size).transpose(1, 2, 0)
                    else:
                        offs = rel_starts[full_idx][:, None] + np.arange(w_size, dtype=np.int64)[None, :]
                        sc_b = signed_call[:, offs].transpose(1, 0, 2)
                        st_b = st_idx[:, offs].transpose(1, 2, 0)
                    dots = np.matmul(sc_b, st_b).transpose(1, 2, 0)
                    mismatches[:, :, w0 + full_idx] = (chunk_counts[:, None, full_idx] - np.rint(dots).astype(np.int32)) // 2
                for wi in np.flatnonzero(~full_mask).tolist():
                    s, e = int(rel_starts[wi]), int(rel_stops[wi])
                    dots = signed_call[:, s:e] @ st_idx[:, s:e].T
                    mismatches[:, :, w0 + wi] = (chunk_counts[:, wi : wi + 1] - np.rint(dots).astype(np.int32)) // 2
                w0 = w1
            return occ_w, n_counts, mismatches

    # Fallback for unsorted sites or non-binary alleles in direct unit calls.
    occ_w = np.unique(window)
    n_counts = np.empty((n_rows, len(occ_w)), dtype=np.int32)
    mismatches = np.empty((n_rows, founders, len(occ_w)), dtype=np.int32)
    local_w = np.searchsorted(occ_w, window)
    haplotypes = prepared.haplotypes
    for row in range(n_rows):
        called = calls[row] >= 0
        where = local_w[called]
        n_counts[row] = np.bincount(where, minlength=len(occ_w))
        called_index = index[called]
        values = calls[row, called]
        for f in range(founders):
            mismatches[row, f] = np.bincount(
                where, weights=values != haplotypes[f, called_index], minlength=len(occ_w)
            )
    return occ_w, n_counts, mismatches


def _identity_batches(panels, columns, prepared):
    """Bound row × founder × window scratch without cutting any row's continuity history."""
    founders = len(prepared.haplotypes)
    for component, (_, calls) in enumerate(panels):
        calls_arr = np.asarray(calls)
        index = columns[component]
        window = prepared.marker_window[index]
        if not len(window):
            continue
        # Two int32 cubes at peak during partition. Keep only the first two ranks
        # afterward so the next batch and the membership mask can reuse the space.
        window_bound = min(prepared.windows, len(window), int(window.max() - window.min()) + 1)
        rows = max(1, _MISMATCH_CHUNK_BYTES // max(1, 8 * founders * window_bound))
        for first in range(0, len(calls_arr), rows):
            yield component, first, calls_arr[first:first + rows], index, window


def _mismatch_allowance(called):
    """Linear error budget. Actual mismatch counts and labels are discrete."""
    return np.maximum(float(LABEL_MIN_ERRORS), LABEL_ERROR_FRACTION * called)


def evaluate_identity_stage(
    panels, prepared: IdentityTruth, flags=None, *, include_single: bool = True, include_set: bool = True, columns=None
) -> tuple[dict, dict]:
    """Compute single and set labels together, sharing one mismatch table per batch of rows."""
    positions = prepared.positions
    founders = len(prepared.haplotypes)
    windows = prepared.windows
    if columns is None:
        columns = _checked_columns(panels, positions)
    centre = prepared.centre
    window_class = prepared.window_class
    eligible = prepared.eligible
    pair_gap = prepared.pair_gap

    keys = [
        f"{kind}_{verdict}_{name}" for kind in ("direct", "gap") for verdict in ("correct", "wrong") for name in STRATA
    ]
    single_result: dict = {key: 0 for key in keys}
    single_result.update(flagged_correct=0, flagged_wrong=0, labelled_cells=0)
    set_result: dict = dict(direct_correct=0, direct_wrong=0, gap_correct=0, gap_wrong=0)

    def _is_flagged(marks: np.ndarray, left: int, right: int) -> bool:
        i = int(np.searchsorted(marks, left, side="right"))
        return i < len(marks) and int(marks[i]) <= right

    single_gap = np.zeros((founders, windows), dtype=np.int32) if include_single else None
    single_pair_class = np.zeros((founders, windows), dtype=np.int8) if include_single else None
    if include_single and single_gap is not None and single_pair_class is not None:
        for f in range(founders):
            ew = np.flatnonzero(eligible[f])
            if len(ew) > 1:
                gaps = np.diff(ew)
                keep = gaps <= COVERAGE_MAX_GAP
                w1s = ew[:-1][keep]
                w2s = ew[1:][keep]
                single_gap[f, w2s] = gaps[keep]
                single_pair_class[f, w2s] = np.where(np.minimum(window_class[f, w1s], window_class[f, w2s]) >= 2, 2, 1)

    cov_single = np.zeros((founders, windows), dtype=bool) if include_single else None
    cov_single_unflagged = np.zeros((founders, windows), dtype=bool) if include_single else None
    bucket_counts = np.zeros(12, dtype=np.int64) if include_single else None
    covered = np.zeros((founders, windows), dtype=bool) if include_set else None
    size_counts = np.zeros(founders + 1, dtype=np.int64) if include_set else None
    set_counts_arr = np.zeros(4, dtype=np.int64) if include_set else None
    empty_i32_2 = np.empty((0, 0), dtype=np.int32)
    empty_i64_1 = np.empty(0, dtype=np.int64)
    empty_b_2 = np.empty((0, 0), dtype=np.bool_)
    wc_c = np.ascontiguousarray(window_class, dtype=np.int8)
    pg_c = np.ascontiguousarray(pair_gap, dtype=np.int32)

    for component, first_row, calls_arr, index, window in _identity_batches(panels, columns, prepared):
        occ_w, n_counts, mm = _component_window_mismatches(calls_arr, index, window, prepared)
        n_rows = len(calls_arr)
        n_occ = len(occ_w)
        if n_occ == 0 or n_rows == 0 or founders == 0:
            continue

        comp_flags = None if flags is None else flags.get(component)
        fast_single = include_single and not comp_flags
        fast_set = include_set
        if fast_single or fast_set:
            labelled_add = _score_identity_batch(
                np.ascontiguousarray(occ_w, dtype=np.int64),
                np.ascontiguousarray(n_counts, dtype=np.int32),
                np.ascontiguousarray(mm, dtype=np.int32),
                wc_c,
                single_gap if single_gap is not None else empty_i32_2,
                pg_c,
                bool(fast_single),
                bool(fast_set),
                bucket_counts if bucket_counts is not None else empty_i64_1,
                cov_single if cov_single is not None else empty_b_2,
                cov_single_unflagged if cov_single_unflagged is not None else empty_b_2,
                size_counts if size_counts is not None else empty_i64_1,
                set_counts_arr if set_counts_arr is not None else empty_i64_1,
                covered if covered is not None else empty_b_2,
            )
            if fast_single:
                single_result["labelled_cells"] += int(labelled_add)
        if include_single and comp_flags:
            if founders > 1:
                part = np.partition(mm, 1, axis=1)
                best = part[:, 0, :].copy()
                second = part[:, 1, :].copy()
                del part
            else:
                best = mm[:, 0, :]
                second = None
            max_err = _mismatch_allowance(n_counts)
            base_ok = (n_counts >= LABEL_MIN_CALLS) & (best <= max_err)
            assert (
                single_gap is not None
                and cov_single is not None
                and cov_single_unflagged is not None
                and bucket_counts is not None
            )
            single_ok = base_ok if second is None else (base_ok & ((second - best) >= LABEL_MARGIN))
            labels_occ = np.where(single_ok, np.argmin(mm, axis=1), -1).astype(np.int32)
            single_result["labelled_cells"] += int(np.count_nonzero(labels_occ >= 0))
            if n_occ >= 16:
                for row in range(n_rows):
                    pos_occ = np.flatnonzero(labels_occ[row] >= 0)
                    if len(pos_occ) < 2:
                        continue
                    marks = comp_flags.get(first_row + row)
                    has_marks = marks is not None and len(marks) > 0
                    labelled = occ_w[pos_occ]
                    row_lbls = labels_occ[row, pos_occ]
                    w1, w2 = labelled[:-1], labelled[1:]
                    f1, f2 = row_lbls[:-1], row_lbls[1:]
                    good = f1 == f2
                    is_gap = (w2 - w1) != 1
                    stratum = np.where(good, np.minimum(window_class[f1, w1], window_class[f1, w2]), window_class[f1, w2])
                    buckets = (is_gap.astype(np.int64) * 2 + (~good).astype(np.int64)) * 3 + stratum
                    bucket_counts += np.bincount(buckets, minlength=12)
                    if has_marks:
                        assert marks is not None
                        idx_f = insertion_indices(marks, centre[w1], right=True)
                        is_fl = (idx_f < len(marks)) & (marks[np.minimum(idx_f, len(marks) - 1)] <= centre[w2])
                        single_result["flagged_correct"] += int(np.count_nonzero(is_fl & good))
                        single_result["flagged_wrong"] += int(np.count_nonzero(is_fl & ~good))
                    max_step = min(COVERAGE_MAX_GAP, len(labelled) - 1)
                    if max_step >= 1:
                        same_run = good
                        for step in range(1, max_step + 1):
                            f1_s = row_lbls[:-step]
                            if step > 1:
                                same_run = same_run[:-1] & (row_lbls[step:] == f1_s)
                            if not np.any(same_run):
                                break
                            w1_s = labelled[:-step]
                            w2_s = labelled[step:]
                            gaps = w2_s - w1_s
                            ok = same_run & (gaps <= COVERAGE_MAX_GAP)
                            if not np.any(ok):
                                continue
                            f_hit = f1_s[ok]
                            w2_hit = w2_s[ok]
                            match_pair = single_gap[f_hit, w2_hit] == gaps[ok]
                            if not np.any(match_pair):
                                continue
                            f_hit = f_hit[match_pair]
                            w2_hit = w2_hit[match_pair]
                            cov_single[f_hit, w2_hit] = True
                            if not has_marks:
                                cov_single_unflagged[f_hit, w2_hit] = True
                            else:
                                assert marks is not None
                                w1_hit = w1_s[ok][match_pair]
                                idx_f = insertion_indices(marks, centre[w1_hit], right=True)
                                is_fl = (idx_f < len(marks)) & (
                                    marks[np.minimum(idx_f, len(marks) - 1)] <= centre[w2_hit]
                                )
                                unf = ~is_fl
                                if np.any(unf):
                                    cov_single_unflagged[f_hit[unf], w2_hit[unf]] = True
            else:
                occ_list = occ_w.tolist()
                for row in range(n_rows):
                    row_arr = labels_occ[row].tolist()
                    labelled_w: list[int] = []
                    labelled_f: list[int] = []
                    for wi_pos, f_val in enumerate(row_arr):
                        if f_val >= 0:
                            labelled_w.append(occ_list[wi_pos])
                            labelled_f.append(f_val)
                    n_lab = len(labelled_w)
                    if n_lab < 2:
                        continue
                    marks = comp_flags.get(first_row + row)
                    has_marks = marks is not None and len(marks) > 0
                    for idx_i in range(n_lab - 1):
                        w1 = labelled_w[idx_i]
                        w2 = labelled_w[idx_i + 1]
                        f1 = labelled_f[idx_i]
                        f2 = labelled_f[idx_i + 1]
                        good = f1 == f2
                        if has_marks and _is_flagged(marks, int(centre[w1]), int(centre[w2])):
                            single_result["flagged_correct" if good else "flagged_wrong"] += 1
                        wc2 = int(window_class[f1, w2])
                        st = min(int(window_class[f1, w1]), wc2) if good else wc2
                        bucket_counts[((1 if w2 != w1 + 1 else 0) * 2 + (0 if good else 1)) * 3 + st] += 1
                    for idx_i in range(n_lab - 1):
                        w1 = labelled_w[idx_i]
                        f1 = labelled_f[idx_i]
                        for idx_j in range(idx_i + 1, n_lab):
                            w2 = labelled_w[idx_j]
                            gap = w2 - w1
                            if gap > COVERAGE_MAX_GAP or labelled_f[idx_j] != f1:
                                break
                            if single_gap[f1, w2] == gap:
                                cov_single[f1, w2] = True
                                if not has_marks or not _is_flagged(marks, int(centre[w1]), int(centre[w2])):
                                    cov_single_unflagged[f1, w2] = True
        del mm

    if include_set and set_counts_arr is not None:
        set_result["direct_correct"] = int(set_counts_arr[0])
        set_result["direct_wrong"] = int(set_counts_arr[1])
        set_result["gap_correct"] = int(set_counts_arr[2])
        set_result["gap_wrong"] = int(set_counts_arr[3])

    if (
        include_single
        and single_pair_class is not None
        and cov_single is not None
        and cov_single_unflagged is not None
        and bucket_counts is not None
    ):
        for ki, kind in enumerate(("direct", "gap")):
            for vi, verdict in enumerate(("correct", "wrong")):
                for si, name in enumerate(STRATA):
                    single_result[f"{kind}_{verdict}_{name}"] = int(bucket_counts[(ki * 2 + vi) * 3 + si])
        for cls_id, name in ((1, "single"), (2, "multi")):
            mask = single_pair_class == cls_id
            single_result[f"coverage_pairs_{name}"] = int(np.count_nonzero(mask))
            single_result[f"coverage_covered_{name}"] = int(np.count_nonzero(mask & cov_single))
            single_result[f"coverage_covered_unflagged_{name}"] = int(np.count_nonzero(mask & cov_single_unflagged))
        single_result["windows"] = int(windows)

    if include_set and covered is not None and size_counts is not None:
        size_counts[0] = 0
        labelled_cells = int(size_counts.sum())
        median = None
        if labelled_cells:
            cumulative = np.cumsum(size_counts)
            middle = np.searchsorted(cumulative, [(labelled_cells - 1) // 2, labelled_cells // 2], side="right")
            median = float(middle.sum() / 2)
        set_result.update(
            labelled_cells=labelled_cells,
            size_median=median,
            coverage_pairs=int(np.count_nonzero(pair_gap)),
            coverage_covered=int(np.count_nonzero(covered)),
        )

    return single_result, set_result


def identity_counts(panels, truth, counts, flags=None, *, prepared: IdentityTruth | None = None) -> dict:
    """Continuity assertions and coverage of one stage's panels on the truth grid (module docstring).

    ``panels``: [(positions, calls [K, L])]; ``truth``: dict(haplotypes int8 [F, L], positions int64 [L]);
    ``counts``: copy_counts; ``flags``: per component {row: sorted int64 flag positions} or None."""
    truth_tables = prepare_identity_truth(truth, counts) if prepared is None else prepared
    single, _ = evaluate_identity_stage(panels, truth_tables, flags, include_single=True, include_set=False)
    return single


def identity_set_counts(panels, truth, counts, *, prepared: IdentityTruth | None = None) -> dict:
    """Set labels, continuity and coverage beside the released identity_counts.

    Inputs have the same axes as identity_counts: panels [(positions, calls [K, L])],
    truth dict(haplotypes [F, L], positions [L]), and sampled copy counts [F, L].
    Results have no prefix; publication adds identity_set_. The median set size is
    over labelled cells only (None when none are labelled).

    Working storage is O(F * W + L), independent of the number of panel rows.
    Coverage is a shared bitmap of eligible pair endpoints, updated one row at a
    time; labels never cross component boundaries. No new compiled kernels are used.
    """
    truth_tables = prepare_identity_truth(truth, counts) if prepared is None else prepared
    _, set_result = evaluate_identity_stage(panels, truth_tables, include_single=False, include_set=True)
    return set_result


def identity_window_diversity(truth, founder_haplotypes) -> dict:
    """Median distinct carried source IDs and founder sequences on the truth grid.

    Sources count every source segment overlapping a window, including a segment
    that starts before it. Sequences compare the complete cross-founder alleles
    within each window. The last partial window counts once, like every other.
    Neither diagnostic depends on reconstructed panels or sampled copy counts.
    """
    mosaics = truth.founder_mosaics
    founder_haplotypes = np.asarray(founder_haplotypes)
    founders, markers = founder_haplotypes.shape
    n_windows = (markers + IDENTITY_WINDOW_MARKERS - 1) // IDENTITY_WINDOW_MARKERS
    sources: list[int] = []
    if n_windows:
        w_starts = np.arange(n_windows, dtype=np.int64) * IDENTITY_WINDOW_MARKERS
        w_stops = np.minimum(w_starts + IDENTITY_WINDOW_MARKERS, markers)
        carried_sets: list[set[int]] = [set() for _ in range(n_windows)]
        for first, end in zip(mosaics.offsets[:-1].tolist(), mosaics.offsets[1:].tolist(), strict=True):
            starts = mosaics.start[first:end]
            src = mosaics.source[first:end].tolist()
            if not src:
                continue
            lefts = (insertion_indices(starts, w_starts, right=True) - 1).tolist()
            rights = insertion_indices(starts, w_stops).tolist()
            for w_idx, (l_i, r_i) in enumerate(zip(lefts, rights, strict=True)):
                l_i = max(0, l_i)
                if l_i >= r_i:
                    continue
                if r_i - l_i == 1:
                    carried_sets[w_idx].add(src[l_i])
                else:
                    carried_sets[w_idx].update(src[l_i:r_i])
        sources = [len(s) for s in carried_sets]

    sequences: list[int] = []
    if markers:
        is_binary = founder_haplotypes.size == 0 or (
            int(founder_haplotypes.min()) >= 0 and int(founder_haplotypes.max()) <= 1
        )
        if founders == 0:
            windows = (markers + IDENTITY_WINDOW_MARKERS - 1) // IDENTITY_WINDOW_MARKERS
            sequences = [0] * windows
        elif is_binary:
            full_w = markers // IDENTITY_WINDOW_MARKERS
            full_end = full_w * IDENTITY_WINDOW_MARKERS
            if full_w:
                packed = np.ascontiguousarray(
                    np.packbits(
                        founder_haplotypes[:, :full_end].reshape(founders, full_w, IDENTITY_WINDOW_MARKERS), axis=2
                    ).transpose(1, 0, 2)
                )
                sequences.extend(len({row.tobytes() for row in packed[w]}) for w in range(full_w))
            if full_end < markers:
                packed_tail = np.packbits(founder_haplotypes[:, full_end:], axis=1)
                sequences.append(len({row.tobytes() for row in packed_tail}))
        else:
            for start in range(0, markers, IDENTITY_WINDOW_MARKERS):
                stop = min(start + IDENTITY_WINDOW_MARKERS, markers)
                sequences.append(len({founder_haplotypes[f, start:stop].tobytes() for f in range(founders)}))
    return dict(
        identity_window_sources_median=float(np.median(sources)) if sources else 0.0,
        identity_window_sequences_median=float(np.median(sequences)) if sequences else 0.0,
    )
