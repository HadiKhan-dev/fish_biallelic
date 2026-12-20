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
    is_binary = prepared.signed_haplotypes is not None and (
        calls.size == 0 or (int(calls.min()) >= -1 and int(calls.max()) <= 1)
    )
    if is_sorted and is_binary:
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

    for component, first_row, calls_arr, index, window in _identity_batches(panels, columns, prepared):
        occ_w, n_counts, mm = _component_window_mismatches(calls_arr, index, window, prepared)
        n_rows = len(calls_arr)
        n_occ = len(occ_w)
        if n_occ == 0 or n_rows == 0 or founders == 0:
            continue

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

        if (
            include_single
            and single_gap is not None
            and cov_single is not None
            and cov_single_unflagged is not None
            and bucket_counts is not None
        ):
            single_ok = base_ok if second is None else (base_ok & ((second - best) >= LABEL_MARGIN))
            labels_occ = np.where(single_ok, np.argmin(mm, axis=1), -1).astype(np.int32)
            single_result["labelled_cells"] += int(np.count_nonzero(labels_occ >= 0))
            comp_flags = None if flags is None else flags.get(component)
            if n_occ >= 16:
                for row in range(n_rows):
                    pos_occ = np.flatnonzero(labels_occ[row] >= 0)
                    if len(pos_occ) < 2:
                        continue
                    marks = None if comp_flags is None else comp_flags.get(first_row + row)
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
                        # Sparse bounded-gap walk over occupied labelled windows: O(n_lab * COVERAGE_MAX_GAP),
                        # independent of the component's total [w_min, w_max) span.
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
                    marks = None if comp_flags is None else comp_flags.get(first_row + row)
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

        if include_set and covered is not None and size_counts is not None:
            members_occ = (mm < best[:, None, :] + LABEL_MARGIN) & base_ok[:, None, :]
            for row in range(n_rows):
                m_occ = members_occ[row]  # (F, W_occ)
                sizes_occ = m_occ.sum(axis=0)
                size_counts += np.bincount(sizes_occ, minlength=founders + 1)
                pos_occ = np.flatnonzero(sizes_occ > 0)
                if len(pos_occ) < 2:
                    continue
                chosen = occ_w[pos_occ]
                m_lab = m_occ[:, pos_occ]
                adj = m_lab[:, :-1] & m_lab[:, 1:]
                right = np.any(adj, axis=0)
                direct = np.diff(chosen) == 1
                set_result["direct_correct"] += int(np.count_nonzero(direct & right))
                set_result["direct_wrong"] += int(np.count_nonzero(direct & ~right))
                set_result["gap_correct"] += int(np.count_nonzero(~direct & right))
                set_result["gap_wrong"] += int(np.count_nonzero(~direct & ~right))
                max_step = min(COVERAGE_MAX_GAP, len(chosen) - 1)
                if max_step >= 1:
                    # Strictly increasing chosen indices ensure any bridged pair with gap <= COVERAGE_MAX_GAP
                    # sits at step <= COVERAGE_MAX_GAP; unlabelled intermediate windows never block a bridge.
                    bridge = adj
                    for step in range(1, max_step + 1):
                        if step > 1:
                            bridge = bridge[:, :-1] & m_lab[:, step:]
                        if not np.any(bridge):
                            break
                        gaps = chosen[step:] - chosen[:-step]
                        ok = gaps <= COVERAGE_MAX_GAP
                        if not np.any(ok):
                            continue
                        w2_ok = chosen[step:][ok]
                        hit = bridge[:, ok] & (pair_gap[:, w2_ok] == gaps[ok][None, :])
                        if np.any(hit):
                            covered[:, w2_ok] |= hit
        del mm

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
