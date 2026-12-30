"""Compare whole founder panels on their original local evidence.

A recombinant can be transmitted many times. Each distinct inherited
word occupies a single additional slot. Keep each proposed founder intact while testing
that shared history, including a junction inside a bin.
"""

from dataclasses import dataclass, replace
from itertools import combinations, product
from math import fsum, log

import numpy as np

from . import path_novelty, path_revision, path_search
from .read_dependence import _view


class Unpriced(Exception):
    """At least this many distinct co-optimal physical renderings remain."""


@dataclass
class _Renderings:
    """One complete family, checked before any signed subset is fitted."""

    labels: np.ndarray
    words: np.ndarray
    correction: np.ndarray
    variants: list
    count: int

    def __iter__(self):
        for selection in product(*(range(len(opts)) for _, opts, _, _ in self.variants)):
            weight = 0.
            for choice, (i, opts, adjusted, mass) in zip(selection, self.variants, strict=True):
                self.words[:, i] = opts[choice]
                self.correction[i] = adjusted[choice]
                weight += mass[choice]
            yield self.words, self.correction, weight


def _histories(grid, blocks, roster, evidence, rates, labels, covered=None, *, limit=None):
    """Joint physical renderings with log probability within the best family.

    A unique rendering has unit weight. The posterior mass of a word
    sums all hidden donor names that spell it. Averaging the existing
    corrected prices thus pays for its emissions once. The work bound
    covers all roles together, before any signed refit takes place.
    """
    donors, groups = path_novelty.descriptors(blocks, grid, roster.paths)
    pooled, _, emitted, _ = evidence
    ties = np.empty(pooled.shape[1], bool)
    trace, correction, _ = path_novelty.histories(evidence, donors, groups, rates, grid.map_work, ties=ties)
    words = labels[np.arange(len(labels))[:, None], trace]
    if covered is None:
        covered = np.empty((0, 0), bool)
    if limit is None:
        limit = len(roster.frequency).bit_length()**2
    total = 1
    variants = []
    # Each role consumes the remaining joint allowance. Retain the
    # words, never a per-variant copy of the diploid likelihood.
    for i in np.flatnonzero(ties):
        if covered.size and covered[:, i].all():
            continue
        options, delta, mass = path_novelty._renderings(
            _view(pooled, np.float64), _view(emitted, np.int64), donors, groups, _view(rates, np.float64),
            _view(labels, np.int64), _view(covered, np.bool_), trace, int(i), limit//total)
        if not len(options):
            raise Unpriced(limit+1)
        if len(options) > 1:
            total *= len(options)
            variants.append((i, options, correction[i]+delta, mass-np.logaddexp.reduce(mass)))
    return _Renderings(labels, words, correction, variants, total)


def _owners(grid, blocks, data, gaps, high, low):
    """Predict the history of each emitted copy under the smaller roster."""
    from .path_shadow import _coverage

    rates = -np.expm1(-path_search.REDRAWS_PER_MORGAN*gaps)
    evidence = path_novelty.conditional(data, blocks, grid, high)
    bins = np.repeat(np.arange(len(grid.rows)), np.diff(np.r_[grid.starts, len(gaps)+1]))
    covered = _coverage(high.paths, low.paths, bins, gaps)
    return covered, _histories(grid, blocks, low, evidence, rates, low.paths[bins], covered)


def _prepare(grid, blocks, gaps, owner, evidence, limit=None):
    rates = -np.expm1(-path_search.REDRAWS_PER_MORGAN*gaps)
    bins = np.repeat(np.arange(len(grid.rows)), np.diff(np.r_[grid.starts, len(gaps)+1]))
    return _histories(grid, blocks, owner, evidence, rates, owner.paths[bins], limit=limit)


def _score(grid, blocks, data, owner, family, detail):
    """Profile one or two optional shared transmissions of the K owners.

    At most two words are changed in an owner move. Integrate over all
    subsets, with the same prior odds of absence and presence for each
    nominated transmission. An intact copy already in the panel supplies
    no extra word. Collapse identical renderings before forming subsets.
    """
    intact = path_search._roster_score(grid, owner)
    price = -np.inf
    values = []
    for shared, correction, weight in family:
        term = _subsets(grid, blocks, data, owner, intact, family.labels, shared, correction)
        price = np.logaddexp(price, term+weight)
        values.append(term)
    if detail is not None:
        detail.append(dict(renderings=len(values), range=(min(values), max(values))))
    return float(price)


def _subsets(grid, blocks, data, owner, intact, words, shared, correction):
    k = len(owner.frequency)
    known = set(path_search._signature(words))
    distinct = {}
    for i, word in enumerate(shared.T):
        key = word.tobytes()
        if key not in known:
            distinct.setdefault(key, []).append(i)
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
            empty = np.zeros((width, len(words)), np.int8)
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


def assignments(grid, blocks, data, gaps, source, candidates, focal, detail=None):
    """Compare both assignments on the already nominated transmitted word."""
    order = np.arange(source.paths.shape[1])
    order[0], order[focal] = focal, 0
    template = path_search.fit(grid, source.paths[:, order])
    evidence = path_novelty.conditional(data, blocks, grid, template, targets=1)
    result = []
    for p in candidates:
        owner = path_search.fit(grid, p.paths)
        result.append(_score(grid, blocks, data, owner, _prepare(grid, blocks, gaps, owner, evidence), detail))
    return result


def contrast(grid, blocks, data, gaps, template, first, second, size, detail=None, *, allowance=None):
    """Two assignments of a common set of observed transmission candidates.

    The two groups at the head of the template are the respective
    private words. All common words still participate as partners.
    """
    if allowance is None:
        allowance = 2*len(first.frequency).bit_length()**2
    if allowance < 2:
        raise Unpriced(2)
    pooled, donors, groups, support = path_novelty.conditional(data, blocks, grid, template, targets=2*size)

    def prepare(owner, start, limit):
        roles = slice(start, start+size)
        evidence = pooled[:, roles], donors[:, roles], groups[:, roles], support[:, roles]
        return _prepare(grid, blocks, gaps, owner, evidence, limit)

    # A comparison needs both complete families. Do not spend a single
    # signed refit on the first if the second cannot be evaluated.
    try:
        left = prepare(first, size, allowance-1)
        right = prepare(second, 0, allowance-left.count)
    except Unpriced as exc:
        raise Unpriced(allowance+1) from exc
    return (_score(grid, blocks, data, first, left, detail),
            _score(grid, blocks, data, second, right, detail))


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
    # A count challenge may have already compared phases with private
    # evidence. Respect its decision. On a fixed membership, any stored
    # phase with the same multiset of local labels is a direct rival.
    choices = {}
    roles = set()
    licensed = set()
    for panel in nominees:
        choices.setdefault(path_search._signature(panel.paths), panel)
        if panel.admitted is None:
            roles.add(np.sort(panel.paths, axis=1).tobytes())
        else:
            licensed.update(path_search._signature(paths) for paths in panel.admitted)
    widths = {len(q.frequency) for q in choices.values()}
    low, high = min(widths), max(widths)
    groups = {}
    for key, panel in choices.items():
        groups.setdefault(len(key), {})[key] = panel
    for q in rivals:
        k = len(q.frequency)
        if not (low <= k <= high):
            continue
        key = path_search._signature(q.paths)
        if len(set(key)) != k:
            continue
        if (low < k < high or key in licensed or
                np.sort(q.paths, axis=1).tobytes() in roles):
            groups.setdefault(k, {}).setdefault(key, q)

    def first(group):
        scores = np.array([path_search._roster_score(grid, p) for p in group])
        return group[path_search._nominate(scores)]

    peers = list(groups.pop(low).values())
    winner = first(peers)
    for k in sorted(groups):
        group = list(groups[k].values())
        trials = [(p, {}) for p in group]
        choice = path_search._admit(grid, blocks, data, gaps, winner, trials, history)
        if choice is None and k < high:
            history.append(dict(operation="count proposals", count=k, accepted=False,
                                tested=sum(bool(e) for _, e in trials)))
            continue
        # Always report the sensitivity at the outermost challenge,
        # including a rejected or tied proposal.
        if choice is None:
            trial = first(group)
            evidence = next(e for p, e in trials if p is trial)
        else:
            trial, evidence = choice
        _comparison(grid, blocks, data, gaps, winner, trial, evidence, choice is not None, history)
        if choice is not None:
            winner = trial
            admitted = {path_search._signature(paths) for paths in winner.admitted}
            peers = [p for p in group if path_search._signature(p.paths) in admitted]

    # Leave every raw score in place for the K+1 transmission contest.
    # Only authorized opponents receive a price on the winner's scale.
    places = {path_search._signature(p.paths): i for i, p in enumerate(rivals)}
    selected = path_search._signature(winner.paths)
    for key, other in choices.items():
        if key != selected and key not in places:
            places[key] = len(rivals)
            rivals.append(other)
    price = path_search._roster_score(grid, winner)
    prices = []
    for other in peers:
        key = path_search._signature(other.paths)
        if key != selected:
            delta = path_search._roster_score(grid, other) - price
            prices.append((places[key], winner.score+delta))
            history.append(path_search._record(other, "parent comparison", False, gain=delta,
                                               unedited=other.score-winner.score))
    return replace(winner, prices=tuple(prices), admitted=None)


def _comparison(grid, blocks, data, gaps, low, high, evidence, accepted, history):
    """Sensitivity diagnostics for a count decision made by the shared admission rule."""
    from .path_shadow import compare as contrast

    if not evidence:
        gain = path_search._roster_score(grid, high) - path_search._roster_score(grid, low)
        margin, private = path_search._separation(grid, blocks, data, gaps, high, low)
        evidence = path_search._count_evidence(high, low, margin, private, gain=gain)
    margin = evidence["count_margin"]
    try:
        result = contrast(grid, blocks, data, gaps, high, low, _owners(grid, blocks, data, gaps, high, low))
    except Unpriced as exc:
        history.append(path_search._record(
            high, "parent comparison", accepted, gain=margin, unedited=high.score-low.score,
            omitted=1, donor_renderings_at_least=exc.args[0], count_ambiguous=True, **evidence))
        return
    history.append(path_search._record(
        high, "parent comparison", accepted, gain=margin, unedited=high.score-low.score,
        sequence_margin=result.sequence, stationary_margin=result.total,
        code=result.code, sequence_conflict=result.conflict, sequence_range=result.sequence_range,
        donor_renderings=result.renderings,
        count_ambiguous=result.ambiguous or (not accepted and margin >= -path_search._SCORE_TOLERANCE),
        changed_sites=result.changed_sites, changed_slots=result.changed_slots, reused_slots=result.reused_slots,
        joint_omission_range=result.omission_range, same_width_converged=result.converged, **evidence))
