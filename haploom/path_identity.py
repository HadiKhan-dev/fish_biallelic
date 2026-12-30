"""What chromosome row correspondences survive a change of explanation?

A component is the scope of a fit. Its labels are not evidence. Keep a
link only as far as the fitted competitors and the balanced one-cut probe
permit. The probe asks about *linkage* at fixed local rows, removing evidence
from marginal label abundance. Its gaps are conditional log contrasts,
not calibrated probabilities or proof that search exhausted the alternatives.
"""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .path_search import _SCORE_TOLERANCE
from .path_sum import analyze


@dataclass(frozen=True)
class Identity:
    """Absolute zero-based retained markers. No changes to content or calls.

    breaks gives the first site of each new segment. flags lists (row,
    first right site) for affected rows, including a replacement of all
    duplicate partners. intervals retains the inclusive uncertainty bounds
    of a cut, or the site extent of content/count disagreement. A gap in
    nats is nominal minus alternative. A positive gap favors the nominal
    path. An alternative index refers to the supplied rivals in input order.
    """

    breaks: tuple[int, ...]
    flags: tuple[tuple[int, int], ...]
    intervals: tuple[dict, ...]
    conflict: np.ndarray | None = None  # disputed calls on the selected K × marker axes

    @property
    def margin(self):
        """Nearest distinct roster on the same scale as the winner."""
        return min((r["gap"] for r in self.intervals if r["kind"] == "tested"), default=None)


def _cover(bounds, bins):
    """Minimum set of cuts meeting every inclusive uncertainty interval.

    The earliest upper bound u and latest lower bound v either intersect
    or require two different cuts. In the latter case move the outermost
    cuts to u and v without losing any covered interval. Each sorted list
    discards every interval at most once. The two ends are treated equally.
    """
    ordered = sorted(set(bounds))
    reverse = sorted((bins-hi, bins-lo) for lo, hi in ordered)
    prefer_high = ordered > reverse
    by_left = ordered.copy()
    by_right = sorted(ordered, key=lambda x: -x[1])
    cuts = []
    lo, hi = 0, bins
    while by_left:
        for remaining in (by_left, by_right):
            while remaining and (remaining[-1][0] <= lo or remaining[-1][1] >= hi):
                remaining.pop()
        if not by_left:
            break
        lo, hi = by_right[-1][1], by_left[-1][0]
        if lo >= hi:
            # On a perfectly reflected tract of even width the two central
            # positions are indistinguishable. Retain the entire interval.
            cuts.append((lo + hi + prefer_high) // 2)
            break
        cuts.extend((lo, hi))
    return sorted(cuts), prefer_high


def _matches(x, y):
    return x[:, None] == np.concatenate((x, y))


def _lost(matches, omissions):
    """Compare multiplicities under every allowed one-copy omission."""
    k = len(matches)
    other = matches[:, k:]
    copies = other.sum(axis=1)
    if omissions:
        copies -= other[:, omissions].any(axis=1)
    return matches[:, :k].sum(axis=1) > copies


def _conserved(labels, k, omissions):
    """Names with the same multiplicity after every allowed projection."""
    names, index = np.unique(labels, return_inverse=True)
    balance = np.bincount(index[k:], minlength=len(names)) - np.bincount(index[:k], minlength=len(names))
    if omissions:
        removed = index[k:][list(omissions)]
        # A label that can be either removed or kept is never invariant.
        if np.all(removed == removed[0]):
            balance[removed[0]] -= 1
        else:
            balance[removed] = -1
    return balance[index] == 0


def _anchors(x, y, omissions, coded):
    """Preserve each conserved name, pooling just the disputed copies.

    The residual of a conserved physical label is conserved too. All
    remaining deficits and surpluses share one anonymous residual. Thus
    any eligible omission gives the same projected column multiset.
    """
    labels = np.concatenate((x, y), dtype=np.int64)
    shared = _conserved(labels, len(x), omissions)
    if shared.all():
        return labels
    if coded:
        physical = labels//3
        coupled = _conserved(physical, len(x), omissions)
        return np.where(shared, labels, np.where(coupled, -2-physical, -1))
    return np.where(shared, labels, -1)


def _histories(paths, rival, omissions=(), *, release=None):
    """Minimal intervals on which one whole-row permutation cannot suffice.

    Row i has at least t copies of its [l,b] string iff the t-th smallest
    last disagreement with it is < l. If the rival's t-th disagreement
    is d and ours is earlier, [d,b] lacks a copy in the rival. Record the
    latest such d for *each row*. A later flank can expose another affected
    row without moving the component's first cut. A new interval containing
    an earlier one for the same row adds no constraint. O(B K² log K) per
    tested rival, O(K²) working space and at most O(BK) disputed rows.
    """
    k = paths.shape[1]
    # Pair complete words before comparing partial words. Count anchor
    # differences once so a disputed site can be tested conditional on
    # all the OTHER sites without rescanning either flank.
    whole = np.ones((k, k + rival.shape[1]), bool)
    physical = np.ones_like(whole) if release is not None else None
    differences = np.zeros(whole.shape, int)
    for x, y in zip(paths, rival, strict=True):
        whole &= _matches(x, y)
        if release is not None:
            physical &= _matches(x//3, y//3)
        labels = _anchors(x, y, omissions, release is not None)
        differences += labels[:k, None] != labels
    missing = _lost(whole, omissions)
    cross = np.full((k, rival.shape[1] - bool(omissions)), -1)
    within = np.full((k, k), -1)
    previous = np.full(k, -1)
    disputed = []
    # Last mismatches depend on every preceding comparable bin.
    for b, (x, y) in enumerate(zip(paths, rival, strict=True)):
        labels = _anchors(x, y, omissions, release is not None)
        local = _matches(x, y)
        if _lost(local, omissions).any():
            scope = differences == (labels[:k, None] != labels)
            # Where the other anchors themselves lack a common matching,
            # history will mark the broken connection. Do not condition
            # the remaining content on an impossible assignment there.
            scope[_lost(scope, omissions)] = True
            lost = missing & _lost(scope & local, omissions)
            if release is not None:
                lost &= _lost(local & physical, omissions)
                _dispute(release, b, lost, scope, x, y, omissions)
            yield "content", b, b, tuple(map(int, np.flatnonzero(lost)))
        x, y = labels[:k], labels[k:]
        if omissions:
            # The possible drops all have the same projected name.
            y = np.delete(y, omissions[0])
        cross[x[:, None] != y] = b
        within[x[:, None] != x] = b
        # A tied transmission can have one extra path. Only a loss
        # even among its best k copies holds for every owner projection.
        rival_order = np.sort(cross, axis=1)[:, :k]
        last = np.where(np.sort(within, axis=1) < rival_order, rival_order, -1).max(axis=1)
        new = last > previous
        for back in np.unique(last[new]):
            affected = np.flatnonzero(new & (last == back))
            disputed.append((int(back) + 1, b, affected))
        np.maximum(previous, last, out=previous)
    # A scarce local string can include a row whose *entire* path is
    # present in both panels. Pair such rows across the full projection
    # first. They contribute equally to every subinterval's multiplicity.
    scarce = missing & ((within < 0).sum(axis=1) > (cross < 0).sum(axis=1))
    for a, b, rows in disputed:
        rows = rows[scarce[rows]]
        if rows.size:
            yield "history", a, b, tuple(map(int, rows))


def _probes(grid, paths):
    """One contrast per distinct nontrivial suffix transposition.

    An equal named redraw law makes each cut score exact. A sample with
    either flank missing then contributes zero. Between consecutive bins
    where paths i,j differ, all cuts give exactly the same two whole paths.
    Exchanging a coincident prefix or suffix is only a renaming.
    "weakest" reports the smallest positive gap beyond numerical
    tolerance for a pair. Even that contrast can be arbitrarily weak.
    Keeping a link makes no calibrated statement about its error rate.
    """
    k = paths.shape[1]
    if k < 2 or len(paths) < 2:
        return
    uniform = np.full(k, 1./k)
    swaps = analyze(*grid.args(paths, uniform), swaps=True, map_work=grid.map_work).swaps
    island = np.r_[0, np.cumsum(grid.reset == 1.)]

    def compare(i):
        result = []
        for j in range(i):
            distinct = np.flatnonzero(paths[:, i] != paths[:, j])
            connected = np.diff(island[distinct]) == 0
            a, b = distinct[:-1][connected], distinct[1:][connected]
            if not len(a):
                continue
            # The endpoints are equivalent. Average to preserve reversal
            # symmetry without multiplying the evidence by the tract width.
            gap = -.5 * (swaps[a, j, i] + swaps[b-1, j, i])
            for t in np.flatnonzero(gap <= _SCORE_TOLERANCE):
                kind = "tie" if gap[t] >= -_SCORE_TOLERANCE else "opposed"
                result.append((kind, int(a[t]+1), int(b[t]), (j, i), float(gap[t])))
            supported = np.flatnonzero(gap > _SCORE_TOLERANCE)
            if len(supported):
                # Equally weak supported links all belong in the record.
                # Choosing one argmin moves the reported location under
                # harmless changes to floating-point reduction order.
                limit = gap[supported].min() + _SCORE_TOLERANCE
                for t in supported[gap[supported] <= limit]:
                    result.append(("weakest", int(a[t]+1), int(b[t]), (j, i), float(gap[t])))
        return result

    for records in grid.map_work(compare, range(1, k)):
        yield from records


def _different_partners(paths):
    """Flag disjoint nonempty sets of duplicate partners at adjacent bins."""
    equal = paths[:, :, None] == paths[:, None, :]
    row = np.arange(paths.shape[1])
    equal[:, row, row] = False
    shared = equal.any(axis=2)
    change = shared[:-1] & shared[1:] & ~(equal[:-1] & equal[1:]).any(axis=2)
    for b, i in zip(*np.nonzero(change), strict=True):
        yield int(b+1), int(i), tuple(map(int, np.flatnonzero(equal[b, i]))), tuple(
            map(int, np.flatnonzero(equal[b+1, i])))


def _labels(bin_starts, paths, rival, released, other):
    """Name an occurrence by its physical row and its released bit or absence.

    Unedited stretches need one symbol per bin. Within a bin only sites
    that distinguish copies of a single physical name can constrain a
    permutation further. Keep such sites singly, including a disputed
    fill on a row that was not edited on the other side.
    """
    starts = bin_starts
    (calls, changed), (compared, revised) = released, other
    at = np.flatnonzero(changed | revised)
    if len(at):
        bins = np.searchsorted(starts, at, side="right")-1
        names = np.column_stack((paths[bins], rival[bins]))
        bits = np.column_stack((calls[:, at].T, compared[:, at].T))
        order = np.argsort(names, axis=1)
        same = np.diff(np.take_along_axis(names, order, axis=1), axis=1) == 0
        differs = np.diff(np.take_along_axis(bits, order, axis=1), axis=1) != 0
        at = at[(same & differs).any(axis=1)]
        starts = np.union1d(starts, np.r_[at, at[at+1 < calls.shape[1]]+1])
    bins = np.searchsorted(bin_starts, starts, side="right")-1
    return starts, 3*paths[bins]+calls[:, starts].T+1, 3*rival[bins]+compared[:, starts].T+1


def _dispute(release, b, lost, scope, x, y, drops):
    """Compare only surplus replacements in the same correspondence class.

    Classes are disjoint apart from the single unrestricted pool for a
    broken anchor. The comparisons after grouping cost quadratic work,
    including all drops.
    """
    conflict, starts, left, right = release
    span = slice(starts[b], starts[b+1] if b+1 < len(starts) else None)
    active = np.flatnonzero(lost)
    classes, group = np.unique(scope[active], axis=0, return_inverse=True)
    for i, eligible in enumerate(classes):
        rows = active[group.ravel() == i]
        before, after = eligible[:len(x)], eligible[len(x):]
        candidates = y[after]
        count = (candidates[:, None] == candidates).sum(axis=1)
        if drops and after[list(drops)].all():
            count -= (candidates[:, None] == y[list(drops)]).all(axis=1)
        more = count > (candidates[:, None] == x[before]).sum(axis=1)
        replacements = right[np.flatnonzero(after)[more], span]
        for row in rows:
            conflict[row, span] |= (replacements != left[row, span]).any(axis=0)


def identity(grid, panel, rivals, indices, *, released=None, project=None):
    """Resolve identity at fixed content and expose the tested scope.

    Supply the component grid, fitted Panel, ordered alternative Panels,
    and absolute retained site numbers in grid order. A tied balanced
    contrast or a tied/better joint rival disallows the disputed link.
    A strictly opposed auxiliary contrast flags a challenge but cannot
    overrule the fitted chromosome model. Keep unaffected rows linked.
    A full reset or loss of all row identities requires a segment break.

    At release, supply the selected calls and edited columns as released
    and the same conditional projection for a competing panel as project.
    Revisions can expose uncertainty inside a bin. They supply no second
    vote on a parent score, a count, or which transmission was omitted.
    """
    paths = panel.paths
    bins, k = paths.shape
    conflict = None if released is None else np.zeros_like(released[0], dtype=bool)
    records, hard, warning = [], [], []
    all_rows = tuple(range(k))

    def note(kind, a, b, rows, gap, evidence, alternative=None, *, starts=grid.starts, **extra):
        whole = kind in ("count", "content", "search", "tested", "nomination")
        first, last = starts[a], starts[b]
        if whole:
            last = starts[b+1]-1 if b+1 < len(starts) else len(indices)-1
        record = dict(kind=kind, first=int(indices[first]), last=int(indices[last]), rows=rows, gap=gap,
                      evidence=evidence, alternative=alternative, cut=None, **extra)
        records.append(record)
        if kind in ("reset", "tie", "history", "untested"):
            hard.append((first, last, record))
        if kind in ("partner", "opposed"):
            warning.append((first, last, record))

    # If a co-winning rotation did not fit the search budget, do not
    # resolve its junction by the arbitrary order of the nominations.
    untested = defaultdict(set)
    for row, cut in panel.untested:
        untested[cut].add(row)
    for cut, rows in sorted(untested.items()):
        note("untested", cut, cut, tuple(sorted(rows)), None, "unresolved joint permutation")
    for b in np.flatnonzero(grid.reset == 1.) + 1:
        note("reset", int(b), int(b), all_rows, 0., "independent redraw")
    for kind, a, b, rows, gap in _probes(grid, paths):
        note(kind, a, b, rows, gap, "equal-frequency suffix")
    for b, row, before, after in _different_partners(paths):
        note("partner", b, b, (row,), None, "duplicate partners", before=before, after=after)
    if not panel.converged:
        note("search", 0, bins-1, all_rows, None, "retained frequency residual above tolerance",
             **panel.frequency_trace())
    from .path_search import _signature

    def compare(index, rival, gap, evidence, drops):
        # Stream one tested assignment, including all its possible
        # omissions, on its own fitted carrier distribution.
        starts, x, y = grid.starts, paths, rival.paths
        release = None
        if released is not None:
            other = project(rival)
            starts, x, y = _labels(starts, x, y, released, other)
            release = conflict, starts, released[0], other[0]
        for kind, a, b, rows in _histories(x, y, drops, release=release):
            note(kind, a, b, rows, gap, evidence, index, starts=starts)

    origins = {i: (gap, drops) for i, gap, drops in panel.tied_origins}
    prices = panel.comparisons(rivals)
    binding = {i for i, _ in panel.co_winners(rivals)}
    selected = _signature(paths)
    for index, rival in enumerate(rivals):
        size = rival.paths.shape[1]
        drops = ()
        if index in panel.unpriced:
            evidence = "unpriced donor renderings"
            note("nomination", 0, bins-1, all_rows, None, evidence, index, count=size)
            compare(index, rival, None, evidence, ())
            continue
        if index in origins:
            gap, drops = origins[index]
            evidence = "tied transmission"
        elif size != k:
            note("count", 0, bins-1, all_rows, float(panel.score-rival.score), "other width",
                 index, count=size, **rival.frequency_trace())
            continue
        elif index not in prices or _signature(rival.paths) == selected:
            note("nomination", 0, bins-1, all_rows, None, "earlier score or same roster",
                 index, count=size, **rival.frequency_trace())
            continue
        else:
            gap, evidence = float(panel.score-prices[index]), "joint score"
        note("tested", 0, bins-1, all_rows, gap, evidence, index, count=size, **rival.frequency_trace())
        if index in binding or index in origins:
            compare(index, rival, gap, evidence, drops)

    # Warnings alone never force a segment break. Each interval contributes
    # once even when several cuts would represent the same connection.
    mandatory = {}
    flags = set()
    for issues in (hard, warning):
        if not issues:
            continue
        # Keep the original set of admissible cuts except where tied
        # assignments resolve one of its intervals down to marker level.
        limits = np.array([(a, b) for a, b, _ in issues])
        axis = np.union1d(grid.starts, limits)
        bounds = np.searchsorted(axis, limits)
        cuts, high = _cover(map(tuple, bounds), len(axis))
        for (a, b), (_, _, record) in zip(bounds, issues, strict=True):
            mid = (a+b)/2
            t = bisect_left(cuts, mid)
            nearby = (c for c in cuts[max(0, t-1):t+1] if a <= c <= b)
            cut = min(nearby, key=lambda c: (abs(c-mid), -c if high else c))
            site = int(indices[axis[cut]])
            record["cut"] = site
            flags.update((row, site) for row in record["rows"])
            if issues is hard:
                mandatory.setdefault(site, set()).update(record["rows"])
    breaks = tuple(sorted(site for site, rows in mandatory.items() if len(rows) == k))
    return Identity(breaks, tuple(sorted(flags)), tuple(records), conflict)


def _aligned_names(blocks, grid, paths):
    """Propose a whole-chromosome alignment for checking dictionary symmetries."""
    visible, uses = np.empty_like(paths), np.empty_like(paths)
    for (a, b), block in zip(grid.spans, blocks, strict=True):
        _, word = np.unique(block.selected.calls, axis=0, return_inverse=True)
        ids = paths[a:b]
        visible[a:b] = word[ids]
        uses[a:b] = np.bincount(ids.ravel())[ids]
    return paths[:, np.lexsort(np.vstack((visible, uses, paths))[::-1])]


def _renaming(x, y, size):
    """Extend a one-to-one local relabelling to unused names by closing each chain."""
    move = np.full(size, -1, np.int64)
    move[x] = y
    targets = move[move >= 0]
    if not np.array_equal(move[x], y) or len(np.unique(targets)) < len(targets):
        return None
    for source in np.setdiff1d(np.flatnonzero(move >= 0), targets):
        last = source
        while move[last] >= 0:
            last = move[last]
        move[last] = source
    unused = np.flatnonzero(move < 0)
    move[unused] = unused
    return move


def same_transmission(blocks, grid, first, other):
    """A change of local names cannot create another explanation.

    Require one consistent bijection per dictionary, preserving the
    released calls, their observation law and both ordered channels.
    If the proposed alignment cannot show this, keep the competitor.
    """
    from .local_release import _ROUNDING
    from .path_data import site_alleles

    if first.shape != other.shape:
        return False
    left = _aligned_names(blocks, grid, first)
    right = _aligned_names(blocks, grid, other)
    bound = 0.
    for (a, b), block in zip(grid.spans, blocks, strict=True):
        if np.array_equal(left[a:b], right[a:b]):
            continue
        size = grid.rows[a]
        p = _renaming(left[a:b], right[a:b], size)
        row = block.selected
        if p is None or not np.array_equal(row.calls, row.calls[p]):
            return False
        witness = getattr(row, "witness", None)
        if witness is not None and not np.array_equal(witness, witness[p]):
            return False
        alt = getattr(row, "consensus_alt_probability", None)
        if alt is not None and not np.allclose(alt, alt[p], rtol=0., atol=_ROUNDING):
            return False
        marks, groups, _ = site_alleles(row)
        if not np.allclose(marks, marks[:, p], rtol=0., atol=_ROUNDING):
            return False
        # A deterministic orientation can have any group name. For
        # uncertain bits preserve the coupling to every other name.
        keep = marks[:, :, 1]
        for i in np.flatnonzero(p != np.arange(size)):
            same = groups == groups[:, i, None]
            moved = groups[:, p] == groups[:, p[i], None]
            if np.any((same != moved) & ((keep[:, i]*(1.-keep[:, i]))[:, None] > _ROUNDING)):
                return False
        # A sum of worst log changes bounds every complete path and
        # therefore their mixture. Include aliases and the unknown slot.
        names = np.r_[p, size]
        positions = (names[:, None]*(size+1) + names).ravel()
        for t in range(a, b):
            law = grid.transfer[:, grid.offsets[t]:grid.offsets[t+1]]
            trial = law[:, positions]
            finite = np.isfinite(law)
            if not np.array_equal(finite, np.isfinite(trial)):
                return False
            diff = np.subtract(law, trial, out=np.zeros_like(law), where=finite)
            bound += np.abs(diff).max(axis=(1, 2)).sum()
            if bound > _SCORE_TOLERANCE:
                return False
    return True
