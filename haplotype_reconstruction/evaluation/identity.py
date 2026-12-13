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
                blocks = np.ascontiguousarray(
                    signed_haplotypes[:, :full_end].reshape(founders, full_w, IDENTITY_WINDOW_MARKERS).transpose(1, 0, 2)
                )
                dots = np.matmul(blocks, blocks.transpose(0, 2, 1))
                pw = (float(IDENTITY_WINDOW_MARKERS) - np.rint(dots)) * 0.5
                pw[:, diag, diag] = np.inf
                distance[:, :full_w] = pw.min(axis=2).T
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
    starts = np.asarray(painting.start, dtype=np.int64)
    ends = np.asarray(painting.end, dtype=np.int64)
    change = np.zeros((founders, len(positions) + 1), np.int64)
    for haplotype in (np.asarray(painting.hap1), np.asarray(painting.hap2)):
        keep = (haplotype >= 0) & (haplotype < founders)
        np.add.at(change, (haplotype[keep], starts[keep]), 1)
        np.add.at(change, (haplotype[keep], ends[keep]), -1)
    counts = np.cumsum(change, axis=1)[:, :-1].astype(np.int32)
    if absent is not None:
        mask = np.asarray(absent, dtype=bool)
        if mask.shape != counts.shape:
            raise InputError("founder absent mask has the wrong axes")
        counts = np.where(mask, np.int32(0), counts)
    return counts


def stratum_counts(panels, matches, truth, counts) -> dict:
    """Per copy stratum: truth alleles, correct and wrong calls of the one-to-one matched rows, and missing."""
    positions = np.asarray(truth["positions"])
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
        index = np.searchsorted(positions, sites)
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
        keep = (stops - starts) >= LABEL_MIN_CALLS
        if not np.any(keep):
            return (
                np.empty(0, dtype=np.int64),
                np.empty((n_rows, 0), dtype=np.int32),
                np.empty((n_rows, founders, 0), dtype=np.int32),
            )
        starts = starts[keep]
        stops = stops[keep]
        occ_w = window[starts]
        called = calls >= 0
        cs = np.empty((n_rows, len(window) + 1), dtype=np.int32)
        cs[:, 0] = 0
        np.cumsum(called, axis=1, out=cs[:, 1:])
        n_counts = cs[:, stops] - cs[:, starts]
        signed_call = np.where(called, 2 * calls.astype(np.int8) - 1, 0).astype(np.float32)
        assert prepared.signed_haplotypes is not None
        st_idx = prepared.signed_haplotypes[:, index]
        mismatches = np.empty((n_rows, founders, len(occ_w)), dtype=np.int32)
        for wi, (s, e) in enumerate(zip(starts.tolist(), stops.tolist(), strict=True)):
            dots = signed_call[:, s:e] @ st_idx[:, s:e].T
            mismatches[:, :, wi] = (n_counts[:, wi : wi + 1] - np.rint(dots).astype(np.int32)) // 2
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


def _window_labels(calls, index, window, haplotypes, windows) -> np.ndarray:
    """int32 [K, W]: each row's truth label per window, -1 where unlabelled."""
    labels = np.full((len(calls), windows), -1, np.int32)
    for row in range(len(calls)):
        called = calls[row] >= 0
        where = window[called]
        n = np.bincount(where, minlength=windows)
        mismatches = np.stack(
            [
                np.bincount(where, weights=calls[row, called] != haplotypes[f, index[called]], minlength=windows)
                for f in range(len(haplotypes))
            ]
        )
        ordered = np.sort(mismatches, axis=0)
        close = ordered[0] <= np.maximum(LABEL_MIN_ERRORS, np.floor(LABEL_ERROR_FRACTION * n))
        if len(haplotypes) > 1:
            close &= ordered[1] - ordered[0] >= LABEL_MARGIN
        labels[row] = np.where(close & (n >= LABEL_MIN_CALLS), np.argmin(mismatches, axis=0), -1)
    return labels


def evaluate_identity_stage(
    panels, prepared: IdentityTruth, flags=None, *, include_single: bool = True, include_set: bool = True
) -> tuple[dict, dict]:
    """Compute identity_counts and/or identity_set_counts in one pass, sharing one mismatch table per component."""
    positions = prepared.positions
    founders = len(prepared.haplotypes)
    windows = prepared.windows
    marker_window = prepared.marker_window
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

    def flagged(component, row, left, right):
        marks = None if flags is None else flags.get(component, {}).get(row)
        if marks is None or not len(marks):
            return False
        i = np.searchsorted(marks, left, side="right")
        return i < len(marks) and marks[i] <= right

    holders: dict[tuple[int, int], list[tuple[int, int]]] = {}
    rows_labels: dict[int, tuple[int, np.ndarray]] = {}
    covered = np.zeros((founders, windows), dtype=bool) if include_set else None
    size_counts = np.zeros(founders + 1, dtype=np.int64) if include_set else None

    for component, (sites, calls) in enumerate(panels):
        calls_arr = np.asarray(calls)
        index = np.searchsorted(positions, np.asarray(sites))
        occ_w, n_counts, mm = _component_window_mismatches(calls_arr, index, marker_window[index], prepared)
        n_rows = len(calls_arr)
        n_occ = len(occ_w)
        if n_occ == 0 or n_rows == 0 or founders == 0:
            if include_set and size_counts is not None:
                size_counts[0] += n_rows * windows
            continue

        if founders > 1:
            part = np.partition(mm, 1, axis=1)
            best = part[:, 0, :]
            second = part[:, 1, :]
        else:
            best = mm[:, 0, :]
            second = None
        max_err = np.maximum(LABEL_MIN_ERRORS, np.floor(LABEL_ERROR_FRACTION * n_counts))
        base_ok = (n_counts >= LABEL_MIN_CALLS) & (best <= max_err)

        w_min = int(occ_w[0])
        w_max = int(occ_w[-1]) + 1
        span = w_max - w_min
        local_occ = occ_w - w_min

        if include_single:
            single_ok = base_ok if second is None else (base_ok & ((second - best) >= LABEL_MARGIN))
            labels_occ = np.where(single_ok, np.argmin(mm, axis=1), -1).astype(np.int32)
            single_result["labelled_cells"] += int(np.count_nonzero(labels_occ >= 0))
            span_labels = np.full((n_rows, span), -1, dtype=np.int32)
            span_labels[:, local_occ] = labels_occ
            rows_labels[component] = (w_min, span_labels)
            for row in range(n_rows):
                pos_occ = np.flatnonzero(labels_occ[row] >= 0)
                if not len(pos_occ):
                    continue
                labelled = occ_w[pos_occ]
                row_lbls = labels_occ[row, pos_occ]
                for w_val, f_val in zip(labelled.tolist(), row_lbls.tolist(), strict=True):
                    holders.setdefault((f_val, w_val), []).append((component, row))
                for w1, w2, f1, f2 in zip(
                    labelled[:-1].tolist(), labelled[1:].tolist(), row_lbls[:-1].tolist(), row_lbls[1:].tolist(), strict=True
                ):
                    good = f1 == f2
                    if flagged(component, row, int(centre[w1]), int(centre[w2])):
                        single_result["flagged_correct" if good else "flagged_wrong"] += 1
                    stratum = min(window_class[f1, w1], window_class[f1, w2]) if good else window_class[f1, w2]
                    kind = "direct" if w2 == w1 + 1 else "gap"
                    single_result[f"{kind}_{'correct' if good else 'wrong'}_{STRATA[stratum]}"] += 1

        if include_set and covered is not None and size_counts is not None:
            members_occ = (mm - best[:, None, :] < LABEL_MARGIN) & base_ok[:, None, :]
            pair_gap_span = pair_gap[:, w_min:w_max]
            covered_span = covered[:, w_min:w_max]
            max_gap = min(COVERAGE_MAX_GAP, span - 1)
            for row in range(n_rows):
                m_occ = members_occ[row]  # (F, W_occ)
                sizes_occ = m_occ.sum(axis=0)
                size_counts += np.bincount(sizes_occ, minlength=founders + 1)
                size_counts[0] += windows - n_occ
                pos_occ = np.flatnonzero(sizes_occ > 0)
                if len(pos_occ) < 2:
                    continue
                chosen = occ_w[pos_occ]
                right = np.any(m_occ[:, pos_occ[:-1]] & m_occ[:, pos_occ[1:]], axis=0)
                direct = np.diff(chosen) == 1
                set_result["direct_correct"] += int(np.count_nonzero(direct & right))
                set_result["direct_wrong"] += int(np.count_nonzero(direct & ~right))
                set_result["gap_correct"] += int(np.count_nonzero(~direct & right))
                set_result["gap_wrong"] += int(np.count_nonzero(~direct & ~right))
                if max_gap >= 1:
                    # Only windows within [w_min, w_max) can participate in a bridge for this component.
                    span_members = np.zeros((founders, span), dtype=bool)
                    span_members[:, local_occ] = m_occ
                    span_labelled = np.zeros(span, dtype=bool)
                    span_labelled[local_occ] = sizes_occ > 0
                    for gap in range(1, max_gap + 1):
                        bridge = span_members[:, :-gap] & span_members[:, gap:]
                        for offset in range(1, gap):
                            stop = span - gap + offset
                            bridge &= span_members[:, offset:stop] | ~span_labelled[offset:stop]
                        covered_span[:, gap:] |= bridge & (pair_gap_span[:, gap:] == gap)

    if include_single:
        for name in ("single", "multi"):
            single_result[f"coverage_pairs_{name}"] = single_result[f"coverage_covered_{name}"] = 0
            single_result[f"coverage_covered_unflagged_{name}"] = 0
        for founder in range(founders):
            eligible_windows = np.flatnonzero(eligible[founder])
            for w1, w2 in zip(eligible_windows[:-1].tolist(), eligible_windows[1:].tolist(), strict=False):
                if w2 - w1 > COVERAGE_MAX_GAP:
                    continue
                name = "multi" if min(window_class[founder, w1], window_class[founder, w2]) >= 2 else "single"
                single_result[f"coverage_pairs_{name}"] += 1
                covered_pair = unflagged = False
                for component, row in set(holders.get((founder, w1), ())) & set(holders.get((founder, w2), ())):
                    w_min, span_labels = rows_labels[component]
                    between = span_labels[row, (w1 - w_min) + 1 : (w2 - w_min)]
                    if np.all((between < 0) | (between == founder)):
                        covered_pair = True
                        if not flagged(component, row, int(centre[w1]), int(centre[w2])):
                            unflagged = True
                            break
                single_result[f"coverage_covered_{name}"] += covered_pair
                single_result[f"coverage_covered_unflagged_{name}"] += unflagged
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


def _row_window_label_sets(calls, index, window, haplotypes, windows) -> np.ndarray:
    """bool [F, W] membership for one row; an all-false window is unlabelled.

    Only one row's founder-by-window mismatch table is built, as in the released
    label evaluator. No row-by-founder-by-window array is retained.
    """
    if not len(haplotypes):
        return np.zeros((0, windows), dtype=bool)
    called = calls >= 0
    where = window[called]
    n = np.bincount(where, minlength=windows)
    called_index, values = index[called], calls[called]
    mismatches = np.stack(
        [np.bincount(where, weights=values != founder[called_index], minlength=windows) for founder in haplotypes]
    )
    best = mismatches.min(axis=0)
    labelled = (n >= LABEL_MIN_CALLS) & (best <= np.maximum(LABEL_MIN_ERRORS, np.floor(LABEL_ERROR_FRACTION * n)))
    return (mismatches - best < LABEL_MARGIN) & labelled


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
            lefts = (np.searchsorted(starts, w_starts, side="right") - 1).tolist()
            rights = np.searchsorted(starts, w_stops, side="left").tolist()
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
