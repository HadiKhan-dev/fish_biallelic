"""Evaluate one inferred block against complete, private founder truth.

Use only after inference. The scorer does not import the simulator or
the fitter. A match holds for the whole block. Segment scores compare
alternative *local* labels. They do not assert physical recombination
or continuity across separately inferred blocks.
"""

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from ._arrays import check_entries


# A switch must save more than 20 called-allele errors to be preferred
# over no switch. Same units as 4.58, with label-independent ties.
SWITCH_COST = 20
_STRATA = ("absent", "single", "multi", "represented")
_STRATIFIED = tuple(f"{s}_{key}" for s in _STRATA for key in ("truth_alleles", "correct", "wrong", "missing"))
COUNTS = (
    "distinct_transmitted_sequences", "recovered_sequences", "missed_sequences",
    "unassigned_sequence_rows", "repeated_sequence_rows", "tied_sequence_rows", "empty_sequence_rows",
    "rows_without_transmitted_target", "strong_sequence_matches", "sequences_without_strong_match",
    "rows_without_strong_match", "excess_row_count", "row_count_deficit",
    "markers", "founder_rows", "truth_founders", "called_alleles", "missing_alleles",
    "called_allele_errors", "matched_called_alleles", "one_to_one_called_allele_errors",
    "unmatched_founder_rows", "unmatched_truth_founders", "unmatched_called_alleles",
    "truth_alleles", "truth_to_panel_errors_missing", "ambiguous_founder_rows",
    "ambiguous_truth_founders", "segment_allele_errors", "segment_label_switches",
    "chimeric_segment_charges", "segment_cost", *_STRATIFIED,
)
MATCH_FIELDS = (
    "predicted_row", "truth_founder", "called_alleles", "errors", "missing", "nearest_errors",
    "nearest_founders", "possible_founders", "possible_rows", "may_be_unmatched",
    "segment_allele_errors", "segment_label_switches",
)


def stratum_totals(copies):
    """Counts for uncovered markers given nonnegative [founder, marker] copies.

    Each founder allele is missing once, whatever the number of sampled
    homologues. Represented combines the single and multiple-copy strata.
    Add this result only for markers outside every scored block.
    """
    check_entries(copies)
    copies = np.asarray(copies)
    if (copies.ndim != 2 or not len(copies) or copies.dtype.kind not in "iu"
            or np.any(copies < 0)):
        raise ValueError("expected nonnegative homologue counts [founder, marker]")
    absent = int(np.count_nonzero(copies == 0))
    single = int(np.count_nonzero(copies == 1))
    represented = copies.size - absent
    out = dict(truth_alleles=copies.size, truth_to_panel_errors_missing=copies.size)
    for key, n in zip(_STRATA, (absent, single, represented-single, represented), strict=True):
        out[key+"_truth_alleles"] = out[key+"_missing"] = n
        out[key+"_correct"] = out[key+"_wrong"] = 0
    return out


def _optimal_edges(points, allowed=None):
    """One maximum score bijection and all edges in any such bijection.

    A row taking the column currently assigned to another row pays the
    point difference. Permutations decompose into cycles, all of which
    cost at least zero at an optimum. An edge is permissible iff some
    return path closes a zero-cost cycle. The all-pairs shortest paths
    use O(K³) work and O(K²) space even if every edge ties.
    """
    n = len(points)
    if allowed is not None:
        # Make one forbidden edge cost more than the total possible
        # spread of the n allowed edges. Retain integer path differences.
        floor = points.min() - n * (points.max() - points.min()) - 1
        points = np.where(allowed, points, floor)
    rows, chosen = linear_sum_assignment(points, maximize=True)
    loss = points[rows, chosen, None] - points[:, chosen]
    distance = loss.copy()
    # The ordered pivots depend on the previous matrix. All source and
    # destination pairs of one pivot are updated together.
    for i in rows:
        np.minimum(distance, distance[:, i, None] + distance[i], out=distance)
    tied = np.empty_like(loss, dtype=bool)
    tied[:, chosen] = loss + distance.T == 0
    return chosen, tied


def _match(right, wrong):
    """Preserve the primary optimum before picking a display representative.

    Maximizing the number correct minimizes wrong plus missing, including
    wholly missing truth rows. Padding forces exactly min(R,F) real
    pairs. Among equal optima prefer more matched calls, then conservatively
    maximize loss on represented and single-copy material, then wrong
    calls in those strata. Only a display tie can remain. All alternatives
    are determined before these conventions, independently of copy counts.
    """
    chosen, possible = _optimal_edges(right["all"])
    allowed = possible
    for points in (right["all"] + wrong["all"], -right["represented"], -right["single"],
                   wrong["represented"], wrong["single"]):
        if not np.any(allowed.sum(axis=1) > 1):
            break
        chosen, allowed = _optimal_edges(points, allowed)
    return chosen, possible


@njit(cache=True, nogil=True)
def _compare(calls, truth, strata):
    """Count cell agreements and the minimum cost sequence in one pass.

    truth and strata are site-major. Charge one radix per error and
    SWITCH_COST radices plus one per switch. A path has fewer switches
    than sites, so equal primary costs prefer fewer switches. A missing
    call cannot favor any donor. Postpone any switch to the next call.
    """
    rows, width = calls.shape
    donors = truth.shape[1]
    size = max(rows, donors)
    counts = np.zeros((2, 3, size, size), np.int64)
    cost = np.empty(donors, np.int64)
    errors, switches = np.empty(rows, np.int64), np.empty(rows, np.int64)
    radix = width+1
    for i in range(rows):
        cost.fill(0)
        best = 0
        for t in range(width):
            allele = calls[i, t]
            if allele < 0:
                continue
            change = best + SWITCH_COST*radix + 1
            best = change + radix
            for j in range(donors):
                different = int(allele != truth[t, j])
                counts[different, strata[t, j], i, j] += 1
                cost[j] = min(cost[j], change) + radix*different
                best = min(best, cost[j])
        switches[i] = best % radix
        errors[i] = best // radix - SWITCH_COST*switches[i]
    return counts, errors, switches


def _points(calls, truth, copies):
    def pack(a):
        return np.require(a, np.int8, ("C", "W"))

    counts, errors, switches = _compare(pack(calls), pack(truth.T), pack(np.minimum(2, copies.T)))
    right, wrong = (dict(zip(("absent", "single", "multi"), row, strict=True)) for row in counts)
    for values in (right, wrong):
        values["represented"] = values["single"] + values["multi"]
        values["all"] = values["represented"] + values["absent"]
    return right, wrong, errors, switches


def _sequence_recovery(truth, copies, errors, called):
    """Credit a distinct transmitted sequence at most once per interval.

    Equivalent founder names collapse before finding nearest neighbours.
    A tie on the observed sites cannot be broken by unobserved alleles
    or by forcing a globally complete assignment. The 90% coverage and
    1% disagreement criteria describe the existing strong-match benchmark.
    They never enter fitting or the cost of an allele.
    """
    present = np.flatnonzero(copies.any(axis=1))
    unique = {truth[i].tobytes(): i for i in present}
    rows = len(called)
    empty = int(np.count_nonzero(called == 0))
    hits = strong = ambiguous = 0
    if unique:
        distances = errors[:, list(unique.values())]
        minimum = distances.min(axis=1)
        nearest = distances == minimum[:, None]
        unambiguous = nearest.sum(axis=1) == 1
        known = unambiguous & (called > 0)
        good = known & (10*called >= 9*truth.shape[1]) & (100*minimum <= called)
        hits = int(nearest[known].any(axis=0).sum())
        strong = int(nearest[good].any(axis=0).sum())
        ambiguous = rows - empty - int(known.sum())
    no_target = 0 if unique else rows - empty
    return dict(distinct_transmitted_sequences=len(unique),
                recovered_sequences=hits, missed_sequences=len(unique)-hits,
                unassigned_sequence_rows=rows-hits, repeated_sequence_rows=rows-hits-empty-ambiguous-no_target,
                tied_sequence_rows=ambiguous, empty_sequence_rows=empty, rows_without_transmitted_target=no_target,
                strong_sequence_matches=strong, sequences_without_strong_match=len(unique)-strong,
                rows_without_strong_match=rows-strong, excess_row_count=max(0, rows-len(unique)),
                row_count_deficit=max(0, len(unique)-rows))


def score_block(calls, truth, copies):
    """Return integer counts and zero-based match records for one block.

    calls [R,w] contains 0, 1 or −1 (withheld). truth and copies [F,w]
    contain complete 0/1 alleles and nonnegative observed homologue counts
    on the same projected markers. A missing truth row costs w. Extra
    predictions count in nearest-row scores but do not replace missing
    truth. Use stratum_totals for wholly uncovered markers.

    Sequence recovery counts the distinct words transmitted in the unit,
    their unambiguous nearest matches and the subset with high coverage
    and low error. These counts can expose a missed sequence even when
    the number of reported rows equals the number of distinct words.

    Each inferred row is printed once, followed by any unmatched truths.
    None denotes an absent endpoint or an undefined measure. Alternatives
    are the possible individual partners in optimal complete assignments.
    They cannot be combined arbitrarily. may_be_unmatched indicates that
    the surplus-side endpoint can be unmatched in a primary optimum.

    Add counts before dividing. founder_rows and truth_founders count
    instances in this block. The caller holds chromosome-level ranges and
    charges each later block start separately. For K=max(R,F), the work
    is O(K²w + K³), storage O(Kw + K²), including ambiguity sets.
    """
    for array in (calls, truth):
        check_entries(array)
    calls, truth = np.asarray(calls), np.asarray(truth)
    counts = stratum_totals(copies)
    copies = np.asarray(copies)
    if (truth.shape != copies.shape or truth.dtype.kind not in "iu"
            or np.any((truth != 0) & (truth != 1))):
        raise ValueError("expected complete binary founder truth matching the copy axes")
    if (calls.ndim != 2 or calls.shape[1] != truth.shape[1] or calls.dtype.kind not in "iu"
            or np.any(calls > 1) or np.any(calls < -1)):
        raise ValueError("expected released 0/1 or withheld −1 alleles on the truth marker axis")
    r, width = calls.shape
    f = len(truth)
    right, wrong, seg, switches = _points(calls, truth, copies)
    chosen, possible = _match(right, wrong)
    errors = wrong["all"][:r, :f]
    nearest = errors.min(axis=1)
    called = (calls >= 0).sum(axis=1)
    counts.update(_sequence_recovery(truth, copies, errors, called))
    matched = chosen[:r] < f
    paired_calls = int(called[matched].sum())
    matched_errors = int(wrong["all"][np.arange(r), chosen[:r]].sum())

    can_drop = possible[:r, f:].any(axis=1)
    can_miss = possible[r:, :f].any(axis=0)
    edges = possible[:r, :f]
    ambiguous_r = edges.sum(axis=1) + can_drop > 1
    ambiguous_f = edges.sum(axis=0) + can_miss > 1
    counts.update(
        markers=width, founder_rows=r, truth_founders=f,
        called_alleles=int(called.sum()), missing_alleles=calls.size-int(called.sum()),
        called_allele_errors=int(nearest.sum()), matched_called_alleles=paired_calls,
        one_to_one_called_allele_errors=matched_errors, unmatched_founder_rows=max(0, r-f),
        unmatched_truth_founders=max(0, f-r), unmatched_called_alleles=int(called.sum())-paired_calls,
        truth_to_panel_errors_missing=truth.size-paired_calls+matched_errors,
        ambiguous_founder_rows=int(ambiguous_r.sum()), ambiguous_truth_founders=int(ambiguous_f.sum()),
        segment_allele_errors=int(seg.sum()), segment_label_switches=int(switches.sum()),
        chimeric_segment_charges=int(nearest.sum()-seg.sum()),
        segment_cost=int(seg.sum()+SWITCH_COST*switches.sum()),
    )
    index = np.arange(len(chosen)), chosen
    for name in _STRATA:
        correct = int(right[name][index].sum())
        incorrect = int(wrong[name][index].sum())
        counts[name+"_correct"] = correct
        counts[name+"_wrong"] = incorrect
        counts[name+"_missing"] -= correct + incorrect

    # Distinct dummy labels all mean the same absence. Avoid declaring
    # ambiguity when only the numbering of dummy rows changes.
    records = []
    for i, j in enumerate(chosen):
        j = int(j)
        inferred, actual = i < r, j < f
        records.append(dict(
            predicted_row=i if inferred else None, truth_founder=j if actual else None,
            called_alleles=int(called[i]) if inferred else 0,
            errors=int(wrong["all"][i, j]) if actual else None,
            missing=width-int(called[i]) if inferred else width,
            nearest_errors=int(nearest[i]) if inferred else None,
            nearest_founders=tuple(map(int, np.flatnonzero(errors[i] == nearest[i]))) if inferred else (),
            possible_founders=tuple(map(int, np.flatnonzero(edges[i]))) if inferred else (),
            possible_rows=tuple(map(int, np.flatnonzero(edges[:, j]))) if actual else (),
            may_be_unmatched=bool(not inferred or not actual or can_drop[i] or can_miss[j]),
            segment_allele_errors=int(seg[i]) if inferred else None,
            segment_label_switches=int(switches[i]) if inferred else None,
        ))
    return {field: counts[field] for field in COUNTS}, records
