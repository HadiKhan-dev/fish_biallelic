"""Compare whole founder panels on their original local evidence.

A recombinant can be transmitted many times. Each distinct inherited
word occupies a single additional slot. Keep each proposed founder intact while testing
that shared history, including a junction inside a bin.
"""

from dataclasses import replace
from itertools import combinations
from math import fsum, log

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


def _score(grid, blocks, data, gaps, owner, evidence):
    """Profile one or two optional shared transmissions of the K owners.

    At most two words are changed in an owner move. Integrate over all
    subsets, with the same prior odds of absence and presence for each
    nominated transmission. An intact copy already in the panel supplies
    no extra word. Collapse identical renderings before forming subsets.
    """
    k = len(owner.frequency)
    rates = -np.expm1(-path_search.REDRAWS_PER_MORGAN*gaps)
    bins = np.repeat(np.arange(len(grid.rows)), np.diff(np.r_[grid.starts, len(gaps)+1]))
    donors, correction, _ = _histories(grid, blocks, owner, evidence, rates)
    words = owner.paths[bins]
    shared = owner.paths[bins[:, None], donors]
    known = set(path_search._signature(words))
    distinct = {}
    for i, word in enumerate(shared.T):
        key = word.tobytes()
        if key not in known:
            distinct.setdefault(key, []).append(i)
    intact = path_search._roster_score(grid, owner)
    if not distinct:
        return intact
    # Equivalent physical renderings have one carrier group. Average
    # over the possible descriptions instead of rewarding duplication.
    columns = [ids[0] for ids in distinct.values()]
    adjustment = [np.logaddexp.reduce(correction[ids])-log(len(ids)) for ids in distinct.values()]
    price = intact
    prior = path_search._path_prior(grid, owner.paths) + (intact-owner.score)
    for size in range(1, len(columns)+1):
        for group in combinations(range(len(columns)), size):
            rendered = np.column_stack((words, shared[:, [columns[i] for i in group]]))
            paths = rendered[grid.starts]
            width = k+size
            empty = np.zeros((width, len(bins)), np.int8)
            panel = replace(owner, paths=paths, frequency=np.full(width, 1./width))
            view = path_revision._compose(data, blocks, grid, panel, (empty, empty.view(bool)), spelling=rendered)
            fitted = path_search.fit(view, paths)
            del view
            # The bound includes the count and path priors for width.
            # Only the K owners are founders. Each extra word pays for
            # its donor history once, relative to its rendered emissions.
            read = fitted.score-path_search._path_prior(grid, paths)
            read += log(width*(width+1)/(k*(k+1)))
            term = read + prior + fsum(adjustment[i] for i in group)
            price = np.logaddexp(price, term)
    # A rendering can duplicate a founder on just one side. Average
    # over the actual distinct choices on each side before comparing.
    return float(price-len(columns)*log(2.))


def assignments(grid, blocks, data, gaps, source, candidates, focal):
    """Compare both assignments on the already nominated transmitted word."""
    order = np.arange(source.paths.shape[1])
    order[0], order[focal] = focal, 0
    template = path_search.fit(grid, source.paths[:, order])
    evidence = path_novelty.conditional(data, blocks, grid, template, targets=1)
    return [_score(grid, blocks, data, gaps, path_search.fit(grid, p.paths), evidence) for p in candidates]


def contrast(grid, blocks, data, gaps, template, first, second, size):
    """Two assignments of a common set of observed transmission candidates.

    The two groups at the head of the template are the respective
    private words. All common words still participate as partners.
    """
    pooled, donors, groups, support = path_novelty.conditional(data, blocks, grid, template, targets=2*size)

    def price(owner, start):
        roles = slice(start, start+size)
        evidence = pooled[:, roles], donors[:, roles], groups[:, roles], support[:, roles]
        return _score(grid, blocks, data, gaps, owner, evidence)

    return price(first, size), price(second, 0)


def leader(grid, panels, history):
    """Return a uniquely leading complete arrangement among raw fitted offers.

    Different visits to the same words are one proposal. The runner-up
    must be a different arrangement. A tied nomination cannot settle a
    count or choose which two arms to transfer.
    """
    top = -np.inf
    offered = {}
    for panel in panels:
        key = path_search._signature(panel.paths)
        if len(set(key)) != len(key):
            continue
        value = path_search._roster_score(grid, panel)
        if key not in offered or offered[key][0] < value:
            offered[key] = value, panel
        top = max(top, value)
    tied = [p for score, p in offered.values() if top-score <= path_search._SCORE_TOLERANCE]
    if len(tied) == 1:
        return tied[0]
    if tied:
        history.append(dict(operation="count proposals", counts=sorted({len(q.frequency) for q in tied}),
                            omitted=len(tied), count_ambiguous=True))
    return None


def compare(grid, blocks, data, gaps, nominees, history, rivals):
    """Admit distinct memberships at every count between the finalists.

    A rejected transmission cannot suppress a supported nomination
    of the same size. Keep every distinct settled proposal available
    for the subsequent origin comparison. A repeated search has no vote.
    """
    choices = {}
    for panel in nominees:
        choices.setdefault(path_search._signature(panel.paths), panel)
    if len(choices) == 1:
        return next(iter(choices.values()))

    groups = {}
    for panel in choices.values():
        groups.setdefault(len(panel.frequency), []).append(panel)
    low, high = min(groups), max(groups)
    for panel in rivals:
        k = len(panel.frequency)
        if low < k < high:
            groups.setdefault(k, []).append(panel)

    def first(group):
        scores = np.array([path_search._roster_score(grid, p) for p in group])
        return group[path_search._nominate(scores)]

    winner = first(groups.pop(low))
    for k in sorted(groups):
        trials = [(p, {}) for p in groups[k]]
        choice = path_search._admit(grid, blocks, data, gaps, winner, trials, history)
        if choice is None and k < high:
            history.append(dict(operation="count proposals", count=k, accepted=False,
                                tested=sum(bool(e) for _, e in trials)))
            continue
        # Always report the sensitivity at the outermost challenge,
        # including a rejected or tied proposal.
        if choice is None:
            trial = first(groups[k])
            evidence = next(e for p, e in trials if p is trial)
        else:
            trial, evidence = choice
        _comparison(grid, blocks, data, gaps, winner, trial, evidence, choice is not None, history)
        if choice is not None:
            winner = trial

    # A rejected membership can still explain a transmitted sequence.
    # Its raw fit is not a comparison of biological identities. Put
    # all such nominations before the boundary, even on a first visit.
    peers = []
    for other in choices.values():
        if other.paths is winner.paths:
            continue
        if len(other.frequency) == len(winner.frequency) == low:
            peers.append(other)
        elif not any(other.paths is p.paths for p in rivals):
            rivals.append(other)

    winner = replace(winner, first_rival=len(rivals))
    price = path_search._roster_score(grid, winner)
    for other in peers:
        delta = path_search._roster_score(grid, other) - price
        history.append(path_search._record(other, "parent comparison", False, gain=delta,
                                           unedited=other.score-winner.score))
        rivals.append(replace(other, score=winner.score+delta))
    return winner


def _comparison(grid, blocks, data, gaps, low, high, evidence, accepted, history):
    """Sensitivity diagnostics for a count decision made by the shared admission rule."""
    from .path_shadow import compare as contrast

    if not evidence:
        gain = path_search._roster_score(grid, high) - path_search._roster_score(grid, low)
        margin, private = path_search._separation(grid, blocks, data, gaps, high, low)
        evidence = path_search._count_evidence(high, low, margin, private, gain=gain)
    margin = evidence["count_margin"]
    result = contrast(grid, blocks, data, gaps, high, low, _owners(grid, blocks, data, gaps, high, low))
    history.append(path_search._record(
        high, "parent comparison", accepted, gain=margin, unedited=high.score-low.score,
        sequence_margin=result.sequence, stationary_margin=result.total,
        code=result.code, sequence_conflict=result.conflict,
        count_ambiguous=result.ambiguous or (not accepted and margin >= -path_search._SCORE_TOLERANCE),
        changed_sites=result.changed_sites, changed_slots=result.changed_slots, reused_slots=result.reused_slots,
        joint_omission_range=result.omission_range, same_width_converged=result.converged, **evidence))
