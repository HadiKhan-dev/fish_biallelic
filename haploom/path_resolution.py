"""Repair a whole nominee on the original signed grid, at every level.

The widest local dictionary is a useful starting point even when its
labels are shared, incomplete or spurious. Retain every wider arrangement
on the way to it. At any width, try both coherent directions, donor tracts
and splits, then compare complete arrangements under one shared-label law.
"""

from dataclasses import dataclass, field, replace
from itertools import chain

import numpy as np

from . import path_directed, path_donor, path_projection
from . import path_search as search
from .path_search import _SCORE_TOLERANCE as TOL


@dataclass
class _Work:
    """Work by move family, pooled across changes of width, never by thread.

    Use the cost of the union of the two incoming panels. One full deletion
    contest and a fixed-width polish cost O(K³ log K) per bin and sample.
    For successive repairs reserve one such envelope for the incumbent and
    each split role (one or two changed paths). Donor visits are charged at
    their actual quadratic contraction cost. No prior can consume another
    copy of a marker, and exhausting work does not certify the fit.
    """

    descend: int
    repairs: int
    visits: int
    sites: int
    # Reattachment can revisit a shorter list of the very same fitted
    # splices. Retain the complete repair once within this projection.
    restored: dict = field(default_factory=dict)

    @classmethod
    def for_join(cls, bins, width, sites):
        cubic = width**3
        scans = cubic * width.bit_length()
        return cls(cubic, 3 * scans, 3 * bins * scans, sites)


def _reduce(grid, panel):
    """Fit whole omissions and changed correspondences on the same signed grid.

    Fit one at a time with the whole available sample team. Keeping a
    cache per omitted path would require cubic, rather than quadratic,
    temporary storage.
    """
    # Streaming best and runner-up. A projection duplicating an omission
    # is the same nomination. A genuine tie cannot choose a descent by row order.
    best, peak, runner = None, -np.inf, -np.inf
    seen = set()
    for paths in path_projection.reductions(grid, panel):
        key = search._signature(paths)
        if key in seen or len(set(key)) != len(key):
            continue
        seen.add(key)
        trial = search.fit(grid, paths)
        score = search._roster_score(grid, trial)
        if score > peak:
            best, peak, runner = trial, score, peak
        else:
            runner = max(runner, score)
    return best if peak > runner + TOL else None


def _restore(grid, panel, work, events):
    """Refit a batch of shared tracts, then allow changes at both ends."""
    k = len(panel.frequency)
    width = max(k, int(grid.rows.max()))
    charge = width**3 * (1 + width.bit_length())
    state = search.Sweep()
    while work.repairs >= charge and work.visits >= k * k:
        work.repairs -= charge
        before = panel
        messages = grid.messages(panel, flanks=True, scales=True)
        intervals, gain, detail = path_donor.scan(grid, panel, messages, budget=work.visits // (k * k))
        work.visits -= detail["visits"] * k * k
        events.append(dict(operation="donor scan", **detail))
        transfers, info = path_donor.relays(
            grid, panel, messages, intervals, gain, work.sites, work.visits // (k * k))
        work.visits -= info["visits"] * k * k
        events.append(info)
        proposals = chain(path_donor.moves(panel.paths, intervals, gain, events), transfers)
        chosen = search._challenge(grid, panel, proposals, events, [], {search._signature(panel.paths)}, messages)
        del proposals, messages, intervals, gain, transfers
        if chosen is not None:
            panel = chosen
        if panel is before and state.reusable is not None:
            # This donor scan changed neither the state nor any input
            # to the preceding completed local sweep. Its untested
            # nominations stay untested in this round too.
            events.append(dict(operation="repeat sweep", reused=True, omitted=state.reusable))
            return panel
        state = search.Sweep()
        refined = search.polish(grid, panel, events, [], progress=state)
        panel = search._unique(grid, refined, events)
        if panel is not refined:
            state.reusable = None
        if len(panel.frequency) != k or panel.score <= before.score + TOL:
            return panel
    events.append(dict(operation="stop", reason="shared-tract work", count=k))
    return panel


def repair(grid, panel, work, events, options):
    """Nominate coherent repairs of the strongest splice in each role.

    A split introduces one word, or can replace a misjoined word by
    two others. In both cases the original and repaired nominations
    face exactly the same subsequent count comparison.
    """
    old = set(search._signature(panel.paths))
    groups = {}
    for trial, _ in options:
        changed = len(set(search._signature(trial.paths)) - old)
        groups.setdefault(changed, []).append(trial)
    for role, group in sorted(groups.items()):
        high = max(p.score for p in group)
        leaders = [p for p in group if high - p.score <= TOL]
        if len(leaders) == 1:
            leader = leaders[0]
            key = leader.paths.tobytes()
            if key not in work.restored:
                work.restored[key] = _restore(grid, leader, work, events)
            yield work.restored[key]
        else:
            events.append(dict(operation="split leaders", new_words=role, omitted=len(leaders)))


def _step(grid, current, events, remaining):
    """One width change, including the cost of all complete refits."""
    k = len(current.frequency)
    if remaining < k**3:
        events.append(dict(operation="stop", reason="width projection", count=k))
        return None, remaining
    trial = _reduce(grid, current)
    if trial is None:
        events.append(dict(operation="stop", reason="tied width projection", count=k))
    return trial, remaining-k**3


def _projected(grid, upper, width, events, work):
    """Keep a complete trajectory even if an intermediate reduction scores worse."""
    yield upper
    # An archived child already supplied the proposals to both searches.
    # When redistributing a shared row use the original dictionaries and
    # the surviving neighbors. A discarded child must not fix its own name.
    cell = replace(grid, archive=(), families=())
    current = upper
    while len(current.frequency) > width:
        reduced, work.descend = _step(cell, current, events, work.descend)
        if reduced is None:
            break
        edits = []
        current = search._unique(cell, search.polish(cell, reduced, edits, []), events)
        # Preserve skipped work and stop reasons without retaining a second
        # set of proposal arrays or rival panels at every visited width.
        limits = [{k: row[k] for k in ("operation", "omitted", "reason") if k in row}
                  for row in search._limits(edits)]
        events.append(search._record(current, "width projection", False, initial=reduced.score,
                                     edits=limits, omitted=search.omissions(limits)))
        yield current

    # A joint change depends on the labels accepted at preceding bins.
    # Revisit them in both directions before pricing a new founder.
    current = search._polish(cell, current, events, [], (path_directed.moves,))
    current = _restore(cell, current, work, events)
    yield current


def _representative(grid, candidates, events, rivals):
    """One nominee from a search, on the same scale before its allele revision.

    The incoming panel may already be the best. A trajectory found twice
    does not have greater support. Keep all genuine competitors for the
    subsequent shared-transmission challenge.
    """
    unique = {}
    for p in candidates:
        key = search._signature(p.paths)
        if key not in unique or p.score > unique[key].score + TOL:
            unique[key] = p
    choices = list(unique.values())
    score = np.array([search._roster_score(grid, p) for p in choices])
    i = int(search._nominate(score))
    tied = np.flatnonzero(score.max() - score <= TOL)
    selected = choices[i]
    record = dict(
        operation="width search",
        counts=[len(p.frequency) for p in choices],
        scores=score.tolist(),
        selected=i,
        tied=tied.tolist(),
    )
    if len({len(choices[j].frequency) for j in tied}) > 1:
        record["count_ambiguous"] = True
    events.append(record)
    rivals.extend(p for j, p in enumerate(choices) if j != i)
    return selected


def settle(grid, panel, events, rivals, capacity, sites):
    """Give each unique arrangement the same opportunity to repair and grow.

    An absent or identical second start carries no extra information.
    The local dictionary determines only where to end the descent.
    """
    width = len(grid.initial.frequency)
    work = _Work.for_join(len(grid.rows), capacity, sites)
    paths = _projected(grid, panel, width, events, work)
    return _representative(grid, paths, events, rivals), work


def narrower(grid, panel, history, rivals, groups=()):
    """A better wide fit can expose a misplaced arm after an earlier split.

    Nominate the strongest wider proposal from each explored background
    and from the pooled transmissions. A raw winner may be worse after
    reduction. Let distinct projections compete at their actual width.
    """
    from .path_profile import leader

    k = len(panel.frequency)
    if k < 2:
        return None
    base = search._roster_score(grid, panel)
    starts = {}
    for group in (*groups, rivals):
        larger = leader(grid, (p for p in group if len(p.frequency) > k), history)
        if larger is not None and search._roster_score(grid, larger) > base + TOL:
            starts.setdefault(search._signature(larger.paths), larger)

    proposals = []
    for larger in starts.values():
        # Charge cubic work at each visited width. A lower scoring
        # intermediate can carry both arms of a rare sequence.
        m = len(larger.frequency)
        remaining = m**3 * m.bit_length()
        path = []
        candidate = larger
        while len(candidate.frequency) >= k:
            candidate, remaining = _step(grid, candidate, history, remaining)
            if candidate is None:
                break
            path.append(candidate)
        if candidate is None:
            continue
        gain = search._roster_score(grid, candidate) - base
        history.append(search._record(candidate, "projection proposal", gain > TOL, gain=gain,
                                      transmitted=m, count_ambiguous=abs(gain) <= TOL))
        if gain > TOL:
            rivals.extend(path[:-1])
            proposals.append(candidate)
    return leader(grid, proposals, history)
