"""Compare whole founder panels on their original local evidence.

One shared recombinant can be transmitted many times. It occupies a
single additional slot. Keep each proposed founder intact while testing
that shared history, including a junction inside a bin.
"""

from dataclasses import replace

import numpy as np

from . import path_novelty, path_revision, path_search


def _histories(grid, blocks, roster, evidence, rates):
    donors, groups = path_novelty.descriptors(blocks, grid, roster.paths)
    return path_novelty.histories(evidence, donors, groups, rates, grid.map_work)


def _owners(grid, blocks, data, gaps, high, low):
    """Predict the history of each emitted copy under the smaller roster."""
    rates = -np.expm1(-path_search.REDRAWS_PER_MORGAN*gaps)
    evidence = path_novelty.conditional(data, blocks, grid, high)
    return _histories(grid, blocks, low, evidence, rates)[0]


def assignments(grid, blocks, data, gaps, source, candidates, focal):
    """Compare intact founder rosters against the same shared transmission.

    The origin comparison already selected which transmitted sequence
    may be inherited. A different founder roster can change its donors,
    but cannot claim another carrier group as the shared event. For
    each roster profile the intact fit and that single rendering.
    """
    rates = -np.expm1(-path_search.REDRAWS_PER_MORGAN*gaps)
    # Pool only the focal response. Its partners and flanking messages
    # still include every transmission, including two copies of itself.
    order = np.arange(source.paths.shape[1])
    order[0], order[focal] = focal, 0
    template = path_search.fit(grid, source.paths[:, order])
    evidence = path_novelty.conditional(data, blocks, grid, template, targets=1)
    bins = np.repeat(np.arange(len(grid.rows)), np.diff(np.r_[grid.starts, len(gaps)+1]))
    empty = np.zeros((len(template.frequency), len(bins)), np.int8)

    def score(roster):
        intact = path_search.fit(grid, roster.paths)
        best = path_search._roster_score(grid, intact)
        assignment, mass, _ = _histories(grid, blocks, roster, evidence, rates)
        words = roster.paths[bins]
        extra = roster.paths[bins, assignment[:, 0]]
        if np.any(np.all(words == extra[:, None], axis=0)):
            return float(best)
        paths = np.column_stack((roster.paths, extra[grid.starts]))
        candidate = replace(template, paths=paths)
        view = path_revision._compose(data, blocks, grid, candidate, (empty, empty.view(bool)),
                                       spelling=np.column_stack((words, extra)))
        fitted = path_search.fit(view, paths)
        # The extra sequence has one shared donor history. Replace its
        # independent founder code with that history relative to the
        # rendered emissions, keeping the roster's own sharing prior.
        read = fitted.score - path_search._path_prior(grid, paths)
        prior = path_search._path_prior(grid, roster.paths) + path_search._shared_labels(grid, roster.paths)[0]
        return float(max(best, read + prior + mass[0]))

    return [score(p) for p in candidates]


def _contenders(grid, lower, upper, rivals, history):
    """Best complete arrangement at each intervening count, on the same grid.

    A loss at the largest count says nothing about the arrangements
    already visited at smaller counts. Do not promote a tied intermediate
    by ordering, or let another visit to the same paths create a tie.
    """
    lo, hi = len(lower.frequency), len(upper.frequency)
    visited = {}
    for p in rivals:
        k = len(p.frequency)
        if lo < k < hi:
            key = path_search._signature(p.paths)
            if len(set(key)) == k:
                visited.setdefault(k, []).append((path_search._roster_score(grid, p), key, p))
    for k in sorted(visited):
        options = visited[k]
        peak = max(score for score, _, _ in options)
        leaders = {key: p for score, key, p in options if peak-score <= path_search._SCORE_TOLERANCE}
        if len(leaders) == 1:
            yield next(iter(leaders.values()))
        else:
            history.append(dict(operation="count proposals", count=k, omitted=len(leaders), count_ambiguous=True))
    yield upper


def compare(grid, blocks, data, gaps, first, second, history, rivals):
    """Compare the settled starts and their intermediate counts in ascending order.

    Every challenger gets the same count and sequence comparison.
    Refit alleles only after the competition, so all panels see the
    same observations. At most one comparison per intermediate count
    adds cubic work in the largest width and one fit at a time.
    """
    winner, upper = sorted((first, second), key=lambda p: len(p.frequency))
    for trial in _contenders(grid, winner, upper, rivals, history):
        winner = _compare(grid, blocks, data, gaps, winner, trial, history, rivals)
    return winner, None


def _compare(grid, blocks, data, gaps, first, second, history, rivals):
    tolerance = path_search._SCORE_TOLERANCE
    same = len(first.frequency) == len(second.frequency)
    evidence = {}
    gain = path_search._roster_score(grid, second) - path_search._roster_score(grid, first)
    if not same:
        from .path_shadow import compare as contrast

        low, high = first, second
        margin, private = path_search._separation(grid, blocks, data, gaps, high, low)
        total, gain = gain, margin
        evidence = path_search._count_evidence(high, low, margin, private, gain=total)
        # Preserve the independent decomposition of count and sequence
        # evidence. It can disclose ambiguity but contributes no extra vote.
        result = contrast(grid, blocks, data, gaps, high, low, _owners(grid, blocks, data, gaps, high, low))
        evidence.update(sequence_margin=result.sequence, stationary_margin=result.total,
                        code=result.code, sequence_conflict=result.conflict,
                        count_ambiguous=result.ambiguous or abs(margin) <= tolerance,
                        changed_sites=result.changed_sites, changed_slots=result.changed_slots,
                        reused_slots=result.reused_slots, joint_omission_range=result.omission_range,
                        same_width_converged=result.converged)
    accepted = gain > tolerance
    history.append(path_search._record(second, "parent comparison", accepted, gain=gain,
                                        unedited=second.score-first.score, **evidence))
    winner, other = (second, first) if accepted else (first, second)
    # Preserve raw fits for a different-width transmission. Only peers
    # at this same count share the final comparison's score scale.
    winner = replace(winner, first_rival=len(rivals))
    if same:
        other = replace(other, score=winner.score-abs(gain))
    if same or not any(other.paths is p.paths for p in rivals):
        rivals.append(other)
    return winner
