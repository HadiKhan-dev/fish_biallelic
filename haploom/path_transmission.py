"""Compare complete founder assignments in the presence of shared transmissions.

Directed changes nominate words, including both ends of a shared tract.
In a nomination, each intact owner must have a representative. In the
subsequent comparison each of the displaced words can instead be a
single inherited transmission with any number of carriers.
"""

from dataclasses import replace
from math import exp, fsum, log, log1p

import numpy as np
from numba import njit

from . import path_donor, path_profile, path_search as search, path_sum
from .local import LargerPanel
from .path_cycle import _rank
from .path_search import _SCORE_TOLERANCE as TOL


@njit(cache=True, nogil=True)
def _cross(transfer, offsets, labels, p, left, right, cut, reset):
    """Posterior changes across one cut. Sum over the other copy and both roles.

    F includes the left bin, B includes the right. For the transition
    T = (1-r)I + r 1 p', the two joint masses are the elementwise
    product of T with F' T B and F T B'. Sum before normalizing.
    Use log mass throughout, including for an unused unexplained state.
    """
    m = len(p)
    lp = np.log(p)
    stay, fresh = log1p(-reset), log(reset)
    result = np.zeros((m, m))
    packed = np.empty((m, m, 2))
    front, back = np.empty_like(result), np.empty_like(result)
    first, second = np.empty_like(result), np.empty_like(result)
    row, col = np.empty(m), np.empty(m)
    pair = np.empty_like(result)
    terms = np.empty(2*m)
    for s in range(len(transfer)):
        a = cut-1
        path_sum._pack(transfer[s], offsets[a], labels[a], labels[a, -1]+1, packed, False)
        path_sum._transfer(left[s, a], packed, front, True, False)
        path_sum._pack(transfer[s], offsets[cut], labels[cut], labels[cut, -1]+1, packed, False)
        path_sum._transfer(right[s, cut], packed, back, False, False)
        path_sum._margins(back, lp, row, col, False)
        for j in range(m):
            for h in range(m):
                first[j, h] = np.logaddexp(stay+back[h, j], fresh+col[j])
                second[j, h] = np.logaddexp(stay+back[j, h], fresh+row[j])
        for i in range(m):
            for j in range(m):
                for h in range(m):
                    terms[h] = front[h, i] + first[j, h]
                    terms[m+h] = front[i, h] + second[j, h]
                move = fresh+lp[j]
                if i == j:
                    move = np.logaddexp(stay, move)
                pair[i, j] = move + path_sum._sum_log(terms)
        norm = path_sum._sum_log(pair.ravel())
        for i in range(m):
            for j in range(m):
                result[i, j] += 2.*exp(pair[i, j]-norm)
    return result


def _flows(grid, panel, messages):
    """Use the component's sample lanes across independent boundaries."""
    transfer, offsets, labels, p, rates = grid.args(panel.paths, panel.frequency)

    # Short spans have fewer cuts than lanes. Split the independent
    # sample sum there, borrowing the same maps as the chromosome fit.
    team = getattr(grid.map_work, "workers", 1)
    pieces = 1+(team-1)//max(1, len(rates))
    step = max(1, (len(transfer)+pieces-1)//pieces)

    def count(job):
        i, part = job
        return i, _cross(transfer[part], offsets, labels, p, messages.left[part],
                         messages.right[part], i+1, rates[i])

    k = len(p)-1
    result = np.zeros((len(rates), k, k))
    jobs = [(i, slice(a, a+step)) for i in range(len(rates)) for a in range(0, len(transfer), step)]
    for i, values in grid.map_work(count, jobs):
        result[i] += values[:k, :k]
    return result


def _links(paths, flows, reset):
    """A contact can lie anywhere between consecutive distinct labels.

    Sum the posterior of each directed change over that interval. Keep no
    edges across an independent region. Fold the ranking over whole tie
    classes, including at the K-th contact.
    """
    island = np.r_[0, np.cumsum(reset == 1.)]
    edges = {}
    for i, row in enumerate(paths.T):
        for j in range(i):
            cuts = np.flatnonzero(row != paths[:, j])
            living = np.diff(island[cuts]) == 0
            a, b = cuts[:-1][living], cuts[1:][living]
            for x, y in ((i, j), (j, i)):
                sums = np.r_[0., np.cumsum(flows[:, x, y])]
                edges[x, y] = a+1, b, sums[b]-sums[a]
    return edges, island


def _side(edge, limit, left):
    """Return the strongest uniquely located leg of a return through a third row."""
    starts, stops, counts = edge
    eligible = np.flatnonzero(stops <= limit if left else starts >= limit)
    if not len(eligible):
        return None
    top = counts[eligible].max()
    leaders = eligible[counts[eligible] >= top-TOL]
    if top > TOL and len(leaders) == 1:
        return int((stops if left else starts)[leaders[0]]), top
    return None


def contacts(paths, flows, reset, record):
    """Propose both reciprocal words and changes through a third donor.

    If the data connect the prefix of i to the suffix of j, the unused
    arms can meet directly or through a third donor z along the middle.
    Rank the chain by its weakest directed contact. This
    priority only allocates search work. It never enters the evidence.
    """
    k = paths.shape[1]
    edges, island = _links(paths, flows, reset)
    # Retain O(B K²) numeric entries. Expand only the top K contacts.
    values = np.concatenate([v for _, _, v in edges.values()])
    floor = max(TOL, np.partition(values, -k-1)[-k-1]+TOL) if len(values) > k else TOL
    selected = {}
    for (i, j), (starts, ends, counts) in edges.items():
        for t in np.flatnonzero(counts > floor):
            a, b = int(starts[t]), int(ends[t])
            selected[i, j, a, b] = (i, j, a, b, float(counts[t]))
    record["contacts"] = len(selected)
    record["omitted"] += int(np.count_nonzero(values > TOL))-len(selected)
    returns, chains = {}, {}
    for i, j, a, b, value in selected.values():
        forward = np.r_[paths[:a, i], paths[a:, j]]
        backward = np.r_[paths[:a, j], paths[a:, i]]
        for h in (i, j):
            yield {h: forward}, dict(move="end", rows=(i, j), cut=(a, b), owner=h)
        yield {i: forward, j: backward}, dict(move="exchange", rows=(i, j), cut=(a, b))
        for z in range(k):
            if z in (i, j):
                continue
            left = _side(edges[j, z], a, True)
            right = _side(edges[z, i], b, False)
            # The second arm can remain on its donor to either end.
            # Store a→b followed by b→c in the same order, whichever
            # leg nominated the chain. The cuts lie in disjoint gaps.
            if left is not None and island[left[0]-1] == island[a]:
                key = (i, j, z, a, left[0])
                chains[key] = key, min(value, left[1])
            if right is not None and island[right[0]] == island[b]:
                key = (z, i, j, right[0], b)
                chains[key] = key, min(value, right[1])
            if left is None or right is None:
                continue
            lo, hi = left[0], right[0]
            if lo < hi and island[lo-1] == island[hi]:
                item = (i, j, z, a, b, lo, hi)
                returns[item] = item, min(value, left[1], right[1])
    chosen, _ = _rank(chains, k, 0., TOL)
    record["omitted"] += len(chains)-len(chosen)
    for (i, j, z, hi, lo), _ in chosen:
        first = np.r_[paths[:hi, i], paths[hi:, j]]
        second = np.r_[paths[:lo, j], paths[lo:, z]]
        for u, v in ((i, j), (j, z)):
            yield {u: first, v: second}, dict(move="chain", rows=(u, v), chain=(i, j, z), cut=(lo, hi))

    chosen, _ = _rank(returns, k, 0., TOL)
    record["omitted"] += len(returns)-len(chosen)
    for (i, j, z, a, b, lo, hi), _ in chosen:
        joined = np.r_[paths[:a, i], paths[a:, j]]
        other = np.r_[paths[:lo, j], paths[lo:hi, z], paths[hi:, i]]
        yield {i: joined, j: other}, dict(move="return", rows=(i, j), cut=(a, b), donor=z, middle=(lo, hi))


def _union(grid, first, second, room):
    """One fitted representative per distinct word on either side.

    Draw K representatives independently from this common fit. Given
    distinct draws, the probability of a particular set is proportional
    to the product of its frequencies. Common factors cancel. This is a
    nomination criterion, not an extra likelihood or a pedigree model.
    """
    a = {x.tobytes(): x for x in first.paths.T}
    b = {x.tobytes(): x for x in second.paths.T}
    size = len(a.keys()-b.keys())
    width = len(a)+size
    if room is not None and width > room:
        raise LargerPanel(width)
    if not 1 <= size <= 2:
        raise ValueError("an owner edit must replace one or two distinct words")
    keys = ([x for x in a if x not in b] + [x for x in b if x not in a] + [x for x in a if x in b])
    words = a | b
    panel = search.fit(grid, np.column_stack([words[x] for x in keys]))
    w = panel.frequency
    priority = fsum(map(log, w[size:2*size]))-fsum(map(log, w[:size]))
    return priority, panel, size


def _replacements(paths, earlier, record):
    """A word lost during count changes may improve another arrangement.

    Restrict nominations to the finalists entering the width search,
    not every partial edit. Compare a distinct word to its unique
    nearest current sequence by number of different bin labels.
    Distance selects work only. It has no weight in either score.
    """
    seen = set(search._signature(paths))
    for panel in earlier:
        for word in panel.T:
            key = word.tobytes()
            if key in seen:
                continue
            seen.add(key)
            distance = np.count_nonzero(paths != word[:, None], axis=0)
            nearest = np.flatnonzero(distance == distance.min())
            if len(nearest) != 1:
                record["omitted"] += len(nearest)
                continue
            owner = int(nearest[0])
            proposed = paths.copy()
            proposed[:, owner] = word
            yield proposed, dict(move="retained path", owner=owner)


def _candidates(grid, base, history, earlier):
    """All suggestions compete on the same intact score before profiling."""
    k = len(base.frequency)
    msg = grid.messages(base, flanks=True, scales=True, swaps=True)
    flows = _flows(grid, base, msg)
    detail = dict(operation="owner suggestions", omitted=0, count=k)
    history.append(detail)
    offers = {}

    def offer(paths, info):
        key = search._signature(paths)
        if key == original or key in offers or len(set(key)) < k:
            return
        trial = search.fit(grid, paths)
        offers[key] = trial, info, search._roster_score(grid, trial)

    original = search._signature(base.paths)
    pending = set()
    events = []
    exchanges = list(search._exchanges(grid, base, msg, events))
    arms = list(path_donor.arms(grid, base, msg, detail))
    del msg
    for _, paths, info in exchanges:
        offer(paths, dict(info, move="exchange"))
    for event in events:
        pending.update(event["affected"])
        detail["omitted"] += event["omitted"]
    for paths, info in arms:
        offer(paths, info)
    for paths, info in _replacements(base.paths, earlier, detail):
        offer(paths, info)
    for updates, info in contacts(base.paths, flows, grid.reset, detail):
        paths = base.paths.copy()
        for row, word in updates.items():
            paths[:, row] = word
        offer(paths, info)
    chosen, _ = _rank(offers, k, -np.inf, TOL)
    detail.update(proposed=len(offers), retained=len(chosen))
    detail["omitted"] += len(offers)-len(chosen)
    return chosen, pending, detail


def resolve(grid, blocks, data, gaps, panel, history, rivals, room=None, *, earlier=()):
    """One owner contest on the complete component, before allele refitting.

    An earlier tie cannot be broken by deciding which of two displayed
    histories to edit. A winning proposal can affect the next assignment
    so re-evaluate every intervening comparison on the current words.
    Never compare two gains measured against different emitted sets.
    """
    k = len(panel.frequency)
    if k < 2 or len(grid.rows) < 2 or panel.tied_origins or panel.unpriced:
        return panel
    if next(panel.co_winners(rivals), None) is not None:
        return panel

    base = search.fit(grid, panel.paths)
    candidates, pending, record = _candidates(grid, base, history, earlier)
    pending.update(panel.untested)
    offers = {}
    for rank, (trial, info, _) in enumerate(candidates):
        priority, template, size = _union(grid, base, trial, room)
        if priority >= -TOL:
            rows = tuple(map(int, np.flatnonzero((base.paths != trial.paths).any(axis=0))))
            offers[rank] = rows, trial, info, template, size, priority
    # Within a sampling tie retain the preceding intact-fit rank.
    # Last-bit shifts must not decide who spends the shared allowance.
    ranked, _ = _rank(offers, k, -np.inf, TOL)
    # One complete rendering score comprises the intact option and at
    # most three nonempty subsets. Share the old per-side allowances
    # across the actual nominations, reserving both sides of each later
    # contest. Rejected and superseded fits still consume their slots.
    limit = 2*len(ranked)*k.bit_length()**2
    record.update(nominated=len(ranked), rendering_limit=limit, renderings_used=0)
    current = base
    prices = panel.comparisons(rivals)
    first = len(rivals)
    used, waiting = set(), set()
    deferred = []

    def compare(entry, reserve, *, verify=False):
        rows, trial, info, template, size, priority = entry
        if current is not base:
            paths = current.paths.copy()
            paths[:, rows] = trial.paths[:, rows]
            words = search._signature(paths)
            if len(set(words)) < k or words == search._signature(current.paths):
                return None
            trial = search.fit(grid, paths)
            priority, template, size = _union(grid, current, trial, room)
            if priority < -TOL:
                return None

        detail = []
        operation = "owner verification" if verify else "owner comparison"
        available = max(0, limit-record["renderings_used"]-reserve)
        try:
            old, proposed = path_profile.contrast(grid, blocks, data, gaps, template, current, trial,
                                                   size, detail, allowance=available)
        except path_profile.Unpriced as exc:
            history.append(dict(operation=operation, **info, omitted=1, sampling=priority,
                                donor_renderings_at_least=exc.args[0], available=available))
            return trial, None
        record["renderings_used"] += sum(q["renderings"] for q in detail)
        gain = proposed-old
        history.append(search._record(
            trial, operation, not verify and gain > TOL, **info, sampling=priority, gain=gain,
            profiles=(old, proposed), donor_profiles=detail, transmitted=k+size, union=template.frequency_trace()))
        return trial, gain

    for i, entry in enumerate(ranked):
        rows, priority = entry[0], entry[-1]
        if used.intersection(rows):
            continue
        # Never choose one of two equally ranked overlapping suggestions
        # by row order. Their physical contacts remain untested.
        if any(j != i and abs(priority-other[-1]) <= TOL and set(rows).intersection(other[0])
               for j, other in enumerate(ranked)):
            record["omitted"] += 1
            continue
        if waiting.intersection(rows):
            # No vote on a row whose earlier assignment is unresolved.
            # Keep its other actual nominations available for release.
            record["omitted"] += 1
            deferred.append((entry, None, None, None))
            continue
        result = compare(entry, 2*(len(ranked)-i-1))
        if result is None:
            continue
        trial, gain = result
        # A tied assignment constrains only its own rows.
        # Keep the measured gap only on this background.
        if gain is None or abs(gain) <= TOL:
            deferred.append((entry, current, trial, gain))
            waiting.update(rows)
            continue
        if gain > TOL:
            prices.clear()
            first = len(rivals)
            rivals.append(replace(current, score=panel.score-gain))
            used.update(rows)
            for row, cut in tuple(pending):
                if row in rows:
                    pending.update((h, cut) for h in rows)
            current = trial
        else:
            rivals.append(replace(trial, score=panel.score+gain))

    # Every change of the roster invalidates the old union, even on
    # disjoint rows. Verify stale rivals once against the final words.
    # A measured tie or stronger rival binds identity, without starting
    # another voting pass. Never invent a gap for unfinished comparisons.
    unpriced = []
    for entry, against, trial, gain in deferred:
        if against is not current:
            checked = compare(entry, 0, verify=True)
            if checked is None:
                continue
            trial, gain = checked
        if gain is None:
            unpriced.append(len(rivals))
            rivals.append(trial)
        else:
            rivals.append(replace(trial, score=panel.score+gain))

    if current is base and first == len(rivals) and pending == set(panel.untested):
        return panel
    prices.update((i, rivals[i].score) for i in range(first, len(rivals)) if i not in unpriced)
    return replace(panel if current is base else current, score=panel.score,
                   prices=tuple(prices.items()), untested=tuple(sorted(pending)), unpriced=tuple(unpriced))
