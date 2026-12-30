"""Shared founder alleles conditional on the two flanks of an omitted interval.

For fair, distinct founder bits x, a sample contributes

    Q(x) = sum_ab q[a,b] L(x[a]+x[b]).

The ordered ancestry probabilities q exclude the entire target. An alias
is a single bit even across individuals. One unexplained copy uses the
cohort ALT marginal, two use its dosage distribution. The product over
samples is a composite likelihood conditional on the assembled paths.
Neither previous calls nor a local panel prior contribute a second time.

Sum the whole joint likelihood when all assignments fit. Otherwise
separate each sample's mass shared by interchangeable labels. That part
depends only on the total ALT count. For each candidate total, retain
the labels of overlapping factors until their final use, then sum them
out. A fixed state budget can force a sample's weaker roles into separate
one-bit factors. Their exterior averages use approximate sample-excluded
messages. These conditional probabilities can miss alternatives spanning
a split. The auxiliary fit contributes no additional likelihood.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from numba import njit
from numba.extending import register_jitable

from .local import WITHHOLD
from .local_sweep import _add, _log, _mul, _weighted
from .local_release import _ROUNDING, _calibrated, redraw_share
from .path_sum import _LOG_TINY
from .read_dependence import _view

_TABLE_BYTES = 1 << 20
_TILE_CELLS = 8192
_LOG_ODDS = math.log((1. - WITHHOLD) / WITHHOLD)


@dataclass(frozen=True)
class SiteRefit:
    """Conditional results on chromosome slots × target sites.

    ALT probabilities average the represented assignments. A call of −1
    withholds the label. Support is favourable carrier mass in samples.
    Witness records sufficient observed carriers for a possible call.
    A refit cannot be its own external witness on these observations.
    Replicated marks support from several carriers before considering
    the anchored single-carrier exception. It is specific to the named
    owner and cannot be acquired by pooling exterior aliases.

    split_factors[L] counts sample factors that required exterior
    averages at each site. message_residual[L] is the largest final
    message change in half-log-odds units there. Zero splits certifies
    an exact sum conditional on the supplied flanks. A small residual
    alone does not. Include any pooled fit used to assess a witness.
    """

    calls: np.ndarray
    alt_probability: np.ndarray
    support: np.ndarray
    witness: np.ndarray
    replicated: np.ndarray
    split_factors: np.ndarray
    message_residual: np.ndarray


@njit
def _aliases(owner):
    code = np.empty(len(owner)+1, np.int64)
    count = 0
    for i in range(len(owner)):
        for j in range(i):
            if owner[j] == owner[i]:
                code[i] = code[j]
                break
        else:
            code[i] = count
            count += 1
    code[-1] = count
    return code


@njit
def _fold(q, code, out):
    """Sum ordered slot probabilities into unordered owner pairs."""
    out.fill(0.)
    for i in range(len(code)):
        a = code[i]
        for j in range(i, len(code)):
            b = code[j]
            w = q[i, j] if i == j else q[i, j] + q[j, i]
            out[min(a, b), max(a, b)] += w
    for i in range(len(out)):
        for j in range(i):
            out[i, j] = out[j, i]


@njit(inline="always")
def _join(labels, i, j):
    """Each successful merge reduces the count. O(K²) over all merges."""
    if labels[i] != labels[j]:
        old = labels[j]
        for t in range(len(labels)):
            if labels[t] == old:
                labels[t] = labels[i]


@njit(inline="always")
def _used(visible, law):
    # A missing observation or a constant dosage likelihood conveys
    # no allele information. This is an input identity, no tolerance
    # on the strength of genuine evidence.
    return visible and (law[0] != law[1] or law[1] != law[2])


@njit
def _orientation(w, gl, bg, labels, identified):
    """Components with pair contrasts but no unary contrast are exactly
    invariant to a simultaneous reversal. Test each contrast at the
    precision of its operands. A small carrier weight is not a tie.
    """
    k = len(labels)
    eps = np.finfo(np.float64).eps
    ref, het, alt = gl-gl.max()
    a, b, c = math.exp(ref), math.exp(het), math.exp(alt)
    # Cancel the common pair weight before comparing dosage curvature.
    # Allow for exponentiation, the sum and subtraction.
    curved = abs(2.*b-(a+c)) > 4.*eps*(2.*b+a+c)
    log_r = math.log(bg[0]+.5*bg[1])
    log_f = math.log(bg[2]+.5*bg[1])
    # The two unknown-copy heterozygote terms have opposite signs.
    # Cancel their shared background contribution before combining
    # them with possibly very deep homozygote likelihoods.
    gap = bg[0]-bg[2]
    resolved = abs(gap) > eps*(bg[0]+bg[2])
    active = False
    for i in range(k):
        degree = 2.*w[i, i]
        for j in range(k):
            if i != j:
                degree += w[i, j]
                if i < j and curved and w[i, j] > 0.:
                    _join(labels, i, j)
        if not degree+w[i, k]:
            continue
        active = True
        # Twice the unary change is (degree+2*u*f)*L2 minus
        # (degree+2*u*r)*L0 plus 2*u*(r-f)*L1. Work in logs so a
        # self pair retains both tails even if L1 is far larger.
        d, u = math.log(degree), math.log(2.*w[i, k])
        x = ref + np.logaddexp(d, u+log_r)
        y = alt + np.logaddexp(d, u+log_f)
        if resolved:
            term = het+u+math.log(abs(gap))
            if gap > 0.:
                y = np.logaddexp(y, term)
            else:
                x = np.logaddexp(x, term)
        # Degree sums up to k contributions. Log mass errors include
        # rounding at the magnitude of each final log value.
        if abs(y-x) > eps*(k+4.+abs(x)+abs(y)):
            identified[i] = True
    return active


@njit(inline="always")
def _units(probability, scaled):
    return probability if scaled else math.log(probability)


@njit
def _evidence(gl, bg, k):
    """Likelihoods indexed by the sum of allele codes 0, 1 and 3 (absent).

    Q is a convex average, no smaller than the least scaled likelihood.
    Use positive ordinary sums if even the maximum of its (k+1)²
    contributions must be normal. Each assignment is reconstructed by
    adding disjoint nonnegative subsets, never by cancelling the peak.
    Deeper observations keep the same operations in log units.
    """
    result = np.zeros(7)
    minimum, peak = gl.min(), gl.max()
    scaled = minimum-peak >= _LOG_TINY + 2.*math.log(k+1.)
    if scaled:
        result[:3] = np.exp(gl-peak)
        minimum -= peak
    else:
        result[:3] = gl
    r = bg[0] + .5*bg[1]
    a = bg[2] + .5*bg[1]
    for i in range(2):
        result[3+i] = _weighted(result[i], result[i+1], r, a, scaled)
    result[6] = _add(_weighted(result[0], result[2], bg[0], bg[2], scaled),
                      _mul(_units(bg[1], scaled), result[1], scaled), scaled)
    return result, minimum, scaled


@njit
def _basis(w, ids, scratch):
    """Positive contributions of every subset of these owners.

    Interior mass has both ends in S, cut mass exactly one, single
    mass one plus an unexplained copy. Adding i outside S increases
    its cut by row[S] = sum(j in S) w[i,j]. Adding i inside instead
    makes those pairs interior. Complementary sets share a cut.
    Each row doubles a prefix, so the work is linear in the table.
    """
    inside, cut, single, row = scratch
    inside[0] = cut[0] = single[0] = row[0] = 0.
    for a, i in enumerate(ids):
        for b in range(a):
            step = 1 << b
            for s in range(step):
                row[step+s] = row[s] + w[i, ids[b]]
        step = 1 << a
        for s in range(step):
            inside[step+s] = inside[s] + row[s] + w[i, i]
            single[step+s] = single[s] + w[i, -1]
            cut[s] += row[s]
        for s in range(step):
            cut[step+s] = cut[step-1-s]


@njit(inline="always")
def _factor(law, inside, cut, single, s, full, exterior, linear):
    """Local assignment s and its complement. The exterior already
    includes every pair without two named endpoints in this region,
    apart from the one-unexplained-copy terms collected in single.
    """
    z = full-s
    value = _add(exterior, _mul(_units(cut[s], linear), law[1], linear), linear)
    value = _add(value, _weighted(law[2], law[0], inside[s], inside[z], linear), linear)
    return _add(value, _weighted(law[4], law[3], single[s], single[z], linear), linear)


@njit
def _tails(ids, table, tails):
    """Accumulate both tails in one geometric series of adjacent sums."""
    size = 1 << len(ids)
    for i in ids:
        size //= 2
        left = right = -np.inf
        for j in range(size):
            x, y = table[2*j], table[2*j+1]
            left = np.logaddexp(left, x)
            right = np.logaddexp(right, y)
            table[j] = np.logaddexp(x, y)
        tails[i, 0] = np.logaddexp(tails[i, 0], left)
        tails[i, 1] = np.logaddexp(tails[i, 1], right)


@njit
def _probabilities(tails):
    # A separate normalization sum can round below its numerator.
    return np.exp(-np.logaddexp(0., tails[:, 0]-tails[:, 1]))


@njit
def _flush(scores, partial):
    for s in range(len(scores)):
        scores[s] += math.log(partial[s])
        partial[s] = 1.


@njit
def _joint(q, gl, bg, observed, code, first, stop):
    """A single region determines its own total. Share the basis across
    adjacent columns with the same aliases. Multiply in ordinary units
    until the next lower bound could underflow, then flush to log units.
    """
    k = code[-1]
    ids = np.arange(k)
    states = 1 << k
    scratch = np.empty((4, states))
    inside, cut, single, _ = scratch
    w = np.empty((k+1, k+1))
    scores = np.zeros((stop-first, states))
    partial = np.ones_like(scores)
    lower = np.zeros(stop-first)
    for n in range(len(q)):
        if not observed[n, first:stop].any():
            continue
        _fold(q[n], code, w)
        _basis(w, ids, scratch)
        for t in range(first, stop):
            if not _used(observed[n, t], gl[n, t]):
                continue
            law, minimum, linear = _evidence(gl[n, t], bg[n, t], k)
            j = t-first
            constant = _mul(_units(w[k, k], linear), law[6], linear)
            if linear:
                if lower[j]+minimum < _LOG_TINY:
                    _flush(scores[j], partial[j])
                    lower[j] = 0.
                for s in range(states):
                    partial[j, s] *= _factor(law, inside, cut, single, s, states-1, constant, True)
                lower[j] += minimum
            else:
                for s in range(states):
                    scores[j, s] += _factor(law, inside, cut, single, s, states-1, constant, False)
    probability = np.empty((stop-first, k))
    for j in range(stop-first):
        _flush(scores[j], partial[j])
        tails = np.full((k, 2), -np.inf)
        _tails(ids, scores[j], tails)
        probability[j] = _probabilities(tails)
    return probability


@njit
def _outside(terms, constant, linear):
    """Sum upper-triangular terms excluding endpoint i or endpoints i,j.

    Prefixes through j-1 have at most one missing endpoint. In reverse,
    suffixes strictly following j contribute all their internal edges.
    Across j, add the legs from every earlier endpoint except i.
    Only disjoint positive sums enter even in a very deep library.
    """
    k = len(terms)
    zero = 0. if linear else -np.inf
    result = np.empty_like(terms)
    prefix = np.empty(k)
    total = constant
    for j in range(k):
        before = terms[j, j]
        for i in range(j):
            result[i, j] = prefix[i]
            prefix[i] = _add(prefix[i], before, linear)
            before = _add(before, terms[i, j], linear)
        prefix[j] = result[j, j] = total
        total = _add(total, before, linear)
        after = zero
        for i in range(j-1, -1, -1):
            prefix[i] = _add(prefix[i], after, linear)
            after = _add(after, terms[i, j], linear)

    across = np.full(k, zero)
    tail = zero
    for j in range(k-1, -1, -1):
        before = tail
        for i in range(j):
            result[i, j] = _add(result[i, j], before, linear)
            before = _add(before, across[i], linear)
        result[j, j] = _add(result[j, j], before, linear)
        tail = _add(_add(tail, across[j], linear), terms[j, j], linear)
        after = zero
        for i in range(j-1, -1, -1):
            result[i, j] = _add(result[i, j], after, linear)
            after = _add(after, across[i], linear)
            across[i] = _add(across[i], terms[i, j], linear)
    return result, total


@njit
def _project(w, law, linear):
    """Project one sample's log likelihood on signed bit pairs.

    F_i and F_ij average Q over all but the indicated fair bits. Up to
    a constant use sum log F_i + sum (log F_ij - log F_i - log F_j).
    Exact for one possible pair. Repeated observations on the same edge
    combine before messages, avoiding a loop between duplicate edges.
    """
    k = len(w)-1
    half = np.empty(2)
    for x in range(2):
        half[x] = _weighted(law[x], law[x+1], .5, .5, linear)
    both = _weighted(half[0], half[1], .5, .5, linear)
    unary = np.empty((k, 2))
    terms = np.empty((k, k))
    without = np.empty((k, k))
    degree = np.zeros(k)
    for i in range(k):
        for x in range(2):
            unary[i, x] = _weighted(law[2*x], law[3+x], w[i, i], w[i, k], linear)
        terms[i, i] = _weighted(unary[i, 0], unary[i, 1], .5, .5, linear)
        # Total incident mass with another named partner, excluding j.
        for j in range(k):
            without[i, j] = degree[i]
            if i != j:
                degree[i] += w[i, j]
            if i < j:
                terms[i, j] = _mul(_units(w[i, j], linear), both, linear)
        tail = 0.
        for j in range(k-1, -1, -1):
            without[i, j] += tail
            if i != j:
                tail += w[i, j]

    outside, _ = _outside(terms, _mul(_units(w[k, k], linear), law[6], linear), linear)
    field = np.zeros(k)
    links = np.zeros((k, k))
    active = np.zeros(k, np.bool_)
    values = np.empty(2)
    for i in range(k):
        active[i] = degree[i]+w[i, i]+w[i, k] > 0.
        for x in range(2):
            inner = _mul(_units(degree[i], linear), half[x], linear)
            mass = _add(outside[i, i], _add(unary[i, x], inner, linear), linear)
            values[x] = _log(mass, linear)
        field[i] = .5*(values[1]-values[0])
    single = field.copy()
    table = np.empty((2, 2))
    for i in range(k):
        if not active[i]:
            continue
        for j in range(i+1, k):
            if not active[j]:
                continue
            wi = _units(without[i, j], linear)
            wj = _units(without[j, i], linear)
            edge = _units(w[i, j], linear)
            for x in range(2):
                left = _add(unary[i, x], _mul(wi, half[x], linear), linear)
                for y in range(2):
                    right = _add(unary[j, y], _mul(wj, half[y], linear), linear)
                    joint = _add(outside[i, j], _mul(edge, law[x+y], linear), linear)
                    table[x, y] = _log(_add(joint, _add(left, right, linear), linear), linear)
            d0, d1 = table[1, 0]-table[0, 0], table[1, 1]-table[0, 1]
            field[i] += .25*(d1+d0)-single[i]
            field[j] += .25*((table[1, 1]-table[1, 0]) + (table[0, 1]-table[0, 0]))-single[j]
            links[i, j] = links[j, i] = .25*(d1-d0)
    return field, links


@njit(inline="always")
def _send(link, field):
    """atanh(tanh(link) tanh(field)) without saturating either argument."""
    # Exact algebraic zero only. A small interaction remains active.
    if link == 0.:
        return 0.
    a, b = abs(link), abs(field)
    value = min(a, b) + .5*(math.log1p(math.exp(-2.*(a+b))) -
                              math.log1p(math.exp(-2.*abs(a-b))))
    return value if (link < 0.) == (field < 0.) else -value


@register_jitable
def _width(k):
    """Whole assignment when its total follows from the bits. Otherwise
    extend each live word in two ways at each total. The ratio table
    occupies at most 1 MiB or one square plane, whichever is larger.
    """
    bits = 1
    while (1 << bits) <= k:
        bits += 1
    budget = max(2, k*k*k*bits)
    # The budget is strictly below 2**(4*bits). Rule out a full
    # table before shifting by a potentially unrepresentable count.
    if k < 4*bits and (1 << k) <= budget:
        return k
    words = min(budget//(2*(k+1)), _TABLE_BYTES//(8*(k+1)**2))
    width = 0
    while (1 << (width+1)) <= words:
        width += 1
    return width


@register_jitable
def _columns(k, words):
    """At most five passes over the samples for the K+1 totals.

    Keep two extensions of each live word in both products and logs.
    At least one word per cell is necessary even when its square
    exceeds the table target. Use that space for a quarter of the totals.
    """
    return max((k+1)//4, _TABLE_BYTES//(32*k*words))


@njit
def _orders(distance):
    """Shortest paths from every label on the full co-exposure graph.
    Charge one step plus the relative log loss of shared exposure.
    """
    k = len(distance)
    # An unrelated graph must not rescale the steps on this graph.
    group = np.arange(k)
    for i in range(k):
        for j in range(i):
            if distance[i, j] > 0.:
                _join(group, i, j)
    peak = np.zeros(k)
    for i in range(k):
        peak[group[i]] = max(peak[group[i]], distance[i].max())
    for i in range(k):
        for j in range(i):
            x = distance[i, j]
            length = 1.+math.log(peak[group[i]])-math.log(x) if x > 0. else np.inf
            distance[i, j] = distance[j, i] = length
    for z in range(k):
        for i in range(k):
            for j in range(k):
                distance[i, j] = min(distance[i, j], distance[i, z]+distance[z, j])
    rank = np.full((k, k), -1, np.int64)
    order = np.empty_like(rank)
    for i in range(k):
        ids = np.argsort(distance[i], kind="mergesort")
        order[i] = ids
        level, value = 0, 0.
        for j in ids:
            if not np.isfinite(distance[i, j]):
                break
            if distance[i, j]-value > _ROUNDING*max(1., distance[i, j]):
                level += 1
                value = distance[i, j]
            rank[i, j] = level
    return order, rank


@njit
def _certificate(strength, rank, component, threshold, width):
    """Choose a root only to order a feasible sum. Charge all orders of
    tied entrants. Keep the same family of full-graph orders at every
    strength, including roots outside this threshold component. Removing
    edges and vertices then cannot increase the minimum required width.
    """
    if len(component) == 1:
        return component[0]
    k = len(rank)
    best, chosen = width+1, -1
    for a in range(k):
        if rank[a, component[0]] < 0:
            continue
        change = np.zeros(k+1, np.int64)
        new = np.zeros(k, np.int64)
        for i in component:
            first = end = rank[a, i]
            new[first] += 1
            for j in component:
                if strength[i, j] >= threshold:
                    end = max(end, rank[a, j])
            if end > first:
                change[first+1] += 1
                change[end+1] -= 1
        live = peak = 0
        for j in range(k):
            live += change[j]
            peak = max(peak, live+max(0, new[j]-1))
        if peak < best:
            best, chosen = peak, a
    return chosen


@njit
def _admit(strength, distance, levels, width):
    """Bisect the feasible strength prefix for each owner simultaneously.

    At a given tier, all owners connected by that or stronger contacts
    pass or fail together. Components that fail can still keep every
    feasible stronger subcomponent. A test touching a different search
    interval has met an already failed component. It cannot meet a
    successful one, as that earlier test would have joined them.

    Within a round the components are disjoint. Across all K roots
    this costs O(K³) per round, O(log K) rounds and O(K²) space.
    """
    k = len(strength)
    orders, rank = _orders(distance)
    lo = np.zeros(k, np.int64)
    hi = np.full(k, len(levels)-1, np.int64)
    group = np.arange(k)
    roots = np.arange(k)
    while (lo < hi).any():
        mid = (lo+hi+1)//2
        part = np.arange(k)
        blocked = np.zeros(k, np.bool_)
        for i in range(k):
            if lo[i] == hi[i]:
                continue
            for j in range(k):
                if strength[i, j] >= levels[mid[i]]:
                    if mid[i] != mid[j]:
                        blocked[i] = True
                    elif i > j:
                        _join(part, i, j)
        for seed in range(k):
            if part[seed] != seed or lo[seed] == hi[seed]:
                continue
            ids = np.flatnonzero(part == seed)
            tier = mid[seed]
            root = -1
            if not blocked[ids].any():
                root = _certificate(strength, rank, ids, levels[tier], width)
            if root < 0:
                hi[ids] = tier-1
            else:
                lo[ids] = tier
                group[ids] = seed
                roots[ids] = root

    # Connected labels keep the same final tier and order. Concatenate
    # the certified components so they never compete for live bits.
    order = np.empty(k, np.int64)
    pos = 0
    for seed in range(k):
        if group[seed] == seed:
            for i in orders[roots[seed]]:
                if group[i] == seed:
                    order[pos] = i
                    pos += 1
    return strength >= levels[lo], order


@njit
def _plan(strength, distance, width):
    """Admit whole contact tiers locally. Share one ALT count globally."""
    k = len(strength)
    flat = strength.ravel()
    values = flat[np.argsort(-flat, kind="mergesort")]
    levels = np.empty(len(values)+1)
    levels[0] = np.inf
    i = hi = 0
    while i < len(values) and values[i] > 0.:
        limit = values[i]*(1.-_ROUNDING)
        hi += 1
        levels[hi] = limit
        while i < len(values) and values[i] >= limit:
            i += 1
    admitted, order = _admit(strength, distance, levels[:hi+1], width)
    pos = np.argsort(order)
    last = pos.copy()
    for i in range(k):
        for j in range(k):
            if admitted[i, j]:
                last[i] = max(last[i], pos[j])
    slots = np.full((k, k), -1, np.int64)
    sizes = np.empty(k, np.int64)
    for j in range(k):
        bit = 0
        for h in range(j+1):
            label = order[h]
            if last[label] >= j:
                slots[j, label] = bit
                bit += 1
        sizes[j] = 1 << (bit-1)
    advance = np.zeros((k, 2*sizes.max()), np.int64)
    for j in range(k):
        for state in range(2*sizes[j]):
            bit = 0
            for h in range(j+1):
                label = order[h]
                if last[label] > j:
                    advance[j, state] |= ((state >> slots[j, label]) & 1) << bit
                    bit += 1
    return admitted, order, pos, slots, sizes, advance


@njit
def _layout(labels):
    """Partition slots and pack the binary states of every region."""
    k = len(labels)
    owners = np.argsort(labels)
    region = np.empty(k, np.int64)
    bounds = np.empty(k+1, np.int64)
    offset = np.empty(k+1, np.int64)
    groups = 0
    for pos, i in enumerate(owners):
        if pos == 0 or labels[i] != labels[owners[pos-1]]:
            bounds[groups] = pos
            groups += 1
        region[i] = groups-1
    bounds[groups] = k
    offset[0] = 0
    for g in range(groups):
        offset[g+1] = offset[g] + (1 << (bounds[g+1]-bounds[g]))
    return region, owners, bounds[:groups+1], offset[:groups+1]


@njit(inline="always")
def _average(x, y, prior, linear):
    return _add(_mul(prior[0], x, linear), _mul(prior[1], y, linear), linear)


@njit
def _region(w, law, linear, ids, scratch, state, constant, unary):
    """Score the same local assignment with or without crossing terms."""
    inside, cut, single, row = scratch
    _basis(w, ids, scratch)
    if unary is not None:
        row[0] = constant
        for a, i in enumerate(ids):
            step = 1 << a
            for s in range(step):
                row[step+s] = _add(row[s], unary[i, 1], linear)
                row[s] = _add(row[s], unary[i, 0], linear)
    full = (1 << len(ids))-1
    for s in range(full+1):
        exterior = constant if unary is None else row[s]
        value = _factor(law, inside, cut, single, s, full, exterior, linear)
        state[s] = _log(value, linear)


@njit
def _condition(w, law, linear, exterior, layout, state, scratch):
    """Average the exterior at product cavity odds. Internal assignments
    use the same basis as the full sum. Crossing pairs reduce to unary
    terms. Also return the average when no owner is fixed.
    """
    region, owners, bounds, offset = layout
    k, groups = len(owners), len(bounds)-1
    zero = 0. if linear else -np.inf
    prior = np.empty((k, 2))
    partner = np.empty((k, 2))
    unary = np.full((k, 2), zero)
    terms = np.full((groups, groups), zero)
    for i in range(k):
        a = region[i]
        for bit in range(2):
            scale = -np.logaddexp(0., 2.*exterior[i]*(1-2*bit))
            prior[i, bit] = math.exp(scale) if linear else scale
        for bit in range(2):
            partner[i, bit] = _average(law[bit], law[bit+1], prior[i], linear)
        ref = _weighted(law[0], law[3], w[i, i], w[i, k], linear)
        alt = _weighted(law[2], law[4], w[i, i], w[i, k], linear)
        terms[a, a] = _add(terms[a, a], _average(ref, alt, prior[i], linear), linear)
        for j in range(i):
            if w[i, j] == 0.:
                continue
            b = region[j]
            x, y = min(a, b), max(a, b)
            mass = _units(w[i, j], linear)
            free = _average(partner[i, 0], partner[i, 1], prior[j], linear)
            terms[x, y] = _add(terms[x, y], _mul(mass, free, linear), linear)
            if a != b:
                for bit in range(2):
                    unary[i, bit] = _add(unary[i, bit], _mul(mass, partner[j, bit], linear), linear)
                    unary[j, bit] = _add(unary[j, bit], _mul(mass, partner[i, bit], linear), linear)

    outside, mean = _outside(terms, _mul(_units(w[k, k], linear), law[6], linear), linear)
    for g in range(groups):
        ids = owners[bounds[g]:bounds[g+1]]
        local = state[offset[g]:offset[g+1]]
        _region(w, law, linear, ids, scratch, local, outside[g, g], unary)
    return _log(mean, linear)


@njit
def _messages(fields, links):
    """Auxiliary product cavities for the parts a separator cannot join.

    K simultaneous passes propagate along any forest. For loops allow
    two further passes, relaxed by the largest incident sum of absolute
    edge slopes. A small residual cannot certify accuracy. The projected
    pair scores never enter the count recurrence as extra evidence.
    """
    k = len(fields)
    messages = np.zeros_like(links)
    total = fields.copy()
    gain = np.zeros(k)
    for i in range(k):
        for j in range(i):
            slope = abs(math.tanh(links[i, j]))
            gain[i] += slope
            gain[j] += slope
    step = 1./(1.+gain.max())
    residual = 0.
    for t in range(3*k):
        residual = 0.
        update = fields.copy()
        for i in range(k):
            for j in range(i):
                x = _send(links[i, j], total[i]-messages[j, i])
                y = _send(links[i, j], total[j]-messages[i, j])
                residual = max(residual, abs(x-messages[i, j]), abs(y-messages[j, i]))
                if t >= k:
                    x = step*x + (1.-step)*messages[i, j]
                    y = step*y + (1.-step)*messages[j, i]
                messages[i, j], messages[j, i] = x, y
                update[j] += x
                update[i] += y
        total = update
        if residual <= .1*_ROUNDING:
            break
    return messages, total, residual


@njit
def _exterior(w, proposal, bg, fields, links, messages, total):
    """Remove this observation's projected terms in one update. Indirect
    dependence through longer loops can remain in the external averages.
    """
    law, _, linear = _evidence(proposal, bg, len(fields))
    field, edge = _project(w, law, linear)
    cavity = fields-field
    for i in range(len(field)):
        for j in range(i):
            link = links[i, j]-edge[i, j]
            cavity[i] += _send(link, total[j]-messages[i, j]-field[j])
            cavity[j] += _send(link, total[i]-messages[j, i]-field[i])
    return cavity


@njit
def _split(w):
    """Take out precisely the mass shared by all labels or label pairs.

    A sample now has likelihood A(total ALT) + mass * R(assignment).
    Only R needs exterior messages. The both-unexplained term stays in R.
    """
    k = len(w)-1
    diagonal, unseen, pair = w[0, 0], w[0, k], w[0, 1]
    for i in range(k):
        diagonal = min(diagonal, w[i, i])
        unseen = min(unseen, w[i, k])
        for j in range(i):
            pair = min(pair, w[i, j])
    mass = w[k, k]
    for i in range(k):
        w[i, i] -= diagonal
        w[k, i] = w[i, k] = w[i, k]-unseen
        mass += w[i, i] + w[i, k]
        for j in range(i):
            w[j, i] = w[i, j] = w[i, j]-pair
            mass += w[i, j]
    # Every summand is nonnegative after removing its orbit minimum.
    # Normalize every positive residual, however small.
    if mass > 0.:
        w /= mass
    return diagonal, unseen, pair, mass


@njit
def _common(k, total, shared, gl, bg):
    """Log A. Use the fair-bit average for provisional messages alone."""
    diagonal, unseen, pair, _ = shared
    if total < 0:
        a = b = .5*k
        aa = bb = .125*k*(k-1)
        ab = 2.*aa
    else:
        a, b = k-total, total
        aa, bb, ab = .5*a*(a-1), .5*b*(b-1), a*b
    x, y = bg[0]+.5*bg[1], bg[2]+.5*bg[1]
    ref = math.log(diagonal*a + pair*aa + unseen*a*x) + gl[0]
    het = math.log(pair*ab + unseen*(a*y + b*x)) + gl[1]
    alt = math.log(diagonal*b + pair*bb + unseen*b*y) + gl[2]
    return np.logaddexp(ref, np.logaddexp(het, alt))


@njit
def _contract(plan, total, weight, base, tails):
    """Sum at one ALT total, then propagate the conditional branch masses.

    At an entry the two log weights include all remaining evidence.
    Their sum gives the suffix likelihood. Their ratio gives the
    conditional probability of each bit, so forward mass never needs
    rescaling, even if the unnormalized likelihood would underflow.
    """
    _, order, _, _, sizes, advance = plan
    k, limit = len(order), sizes.max()
    ratio = np.empty((k, k+1, limit))
    current = np.full((k+1, limit), -np.inf)
    other = np.empty_like(current)
    current[total, 0] = 0.
    for j in range(k-1, -1, -1):
        size = sizes[j]
        other.fill(-np.inf)
        for count in range(max(0, total-k+j), min(j, total)+1):
            for s in range(size):
                x = current[count, advance[j, s]] + weight[j, s]
                y = current[count+1, advance[j, s+size]] + weight[j, s+size]
                # Store smaller / larger and use the sign for the
                # preferred bit. A tied impossible suffix stays at -inf.
                if y > x:
                    v = math.exp(x-y)
                    ratio[j, count, s] = -v
                    other[count, s] = y + math.log1p(v)
                else:
                    v = 1. if x == -np.inf else math.exp(y-x)
                    ratio[j, count, s] = v
                    other[count, s] = x + math.log1p(v)
        current, other = other, current

    log_mass = base + current[0, 0]
    if log_mass == -np.inf:
        return
    current.fill(0.)
    current[0, 0] = 1.
    for j in range(k):
        size = sizes[j]
        other.fill(0.)
        ref = alt = 0.
        for count in range(max(0, total-k+j), min(j, total)+1):
            for s in range(size):
                mass = current[count, s]
                if mass == 0.:
                    continue
                v = ratio[j, count, s]
                large = mass/(1.+abs(v))
                small = abs(v)*large
                # Negative zero still means ALT owns the larger mass.
                x, y = (small, large) if math.copysign(1., v) < 0. else (large, small)
                other[count, advance[j, s]] += x
                other[count+1, advance[j, s+size]] += y
                ref += x
                alt += y
        i = order[j]
        tails[i, 0] = np.logaddexp(tails[i, 0], log_mass+math.log(ref))
        tails[i, 1] = np.logaddexp(tails[i, 1], log_mass+math.log(alt))
        current, other = other, current


@njit(inline="always")
def _stack(scores, partial, i, factor, common, state):
    """Multiply centered probabilities, each at most one. If a product
    would become subnormal, finish the preceding block and use both
    original log operands for the current factor, including tiny tails.
    """
    product = partial[i]*factor
    if product >= np.finfo(np.float64).tiny:
        partial[i] = product
    else:
        scores[i] += math.log(partial[i]) + np.logaddexp(common, state)
        partial[i] = 1.


@njit
def _insert(plan, layout, state, mean, common, divided, weight, unary, products, single, shift):
    """The sample mean cancels the first ratio's denominator. Insert the
    core directly. Only additional one-bit terms need normalization.
    """
    _, _, pos, slots, sizes, _ = plan
    _, ids, bounds, offset = layout
    core = ids[:bounds[1]]
    last = pos[core].max()
    take = np.zeros(2*sizes[last], np.int64)
    for j, i in enumerate(core):
        bit = slots[last, i]
        for s in range(len(take)):
            take[s] |= ((s >> bit) & 1) << j

    linear = np.exp(state)
    for u in range(len(common)):
        a = math.exp(common[u])
        for s in range(len(take)):
            j = take[s]
            _stack(weight[u, last], products[u, last], s, a+linear[j], common[u], state[j])
        if not divided:
            continue
        norm = np.logaddexp(common[u], mean)
        for g in range(1, len(bounds)-1):
            i = ids[bounds[g]]
            shift[u, i] += norm
            for bit in range(2):
                j = offset[g]+bit
                _stack(unary[u, i], single[u, i], bit, a+linear[j], common[u], state[j])


@njit
def _count_tile(q, gl, bg, code, sample, plan, fields, links, messages,
                total, proposal, lo, hi):
    """Prepare only the current totals. The selected labels of each
    factor form a clique, so all are live at their last entry. Additional
    labels get their own one-bit likelihood ratios under the same cavity.
    """
    admitted, order, _, _, sizes, _ = plan
    k = len(order)
    limit = 2*sizes.max()
    weight = np.zeros((hi-lo, k, limit))
    unary = np.zeros((hi-lo, k, 2))
    products = np.ones_like(weight)
    single = np.ones_like(unary)
    shift = np.zeros((hi-lo, k))
    base = np.zeros(hi-lo)
    common = np.empty(hi-lo)
    scratch = np.empty((4, limit))
    w = np.empty((k+1, k+1))
    split = 0
    for n in range(len(q)):
        if not sample[n]:
            continue
        _fold(q[n], code, w)
        shared = _split(w)
        g = gl[n]-gl[n].max()
        for u in range(len(base)):
            common[u] = _common(k, lo+u, shared, g, bg[n])
        if shared[-1] == 0.:
            base += common
            continue
        role = shared[-1]*w[:k].sum(axis=1)
        # A prefix of exposure levels fits iff it ends before the
        # strongest missing edge. Retain the entire last eligible tier.
        missing = 0.
        for i in range(k):
            for j in range(i):
                if not admitted[i, j]:
                    missing = max(missing, min(role[i], role[j]))
        keep = role > missing*(1.+_ROUNDING)
        layout = _layout(np.where(keep, 0, 1+np.arange(k)))
        law, _, linear = _evidence(g, bg[n], k)
        scale = math.log(shared[-1])
        if missing > 0.:
            split += 1
            state = np.empty(layout[-1][-1])
            cavity = _exterior(w, proposal[n], bg[n], fields, links, messages, total)
            mean = _condition(w, law, linear, cavity, layout, state, scratch) + scale
        else:
            # All active roles are in the first region. No factor
            # depends on the exterior, including the unknown-only case.
            _, ids, bounds, offset = layout
            state = np.empty(offset[1])
            constant = _mul(_units(w[k, k], linear), law[6], linear)
            _region(w, law, linear, ids[:bounds[1]], scratch, state, constant, None)
            mean = 0.
        state += scale
        _insert(plan, layout, state, mean, common, missing > 0., weight, unary, products, single, shift)
    for u in range(len(base)):
        for j in range(k):
            _flush(unary[u, order[j]], single[u, order[j]])
            unary[u, order[j]] -= shift[u, order[j]]
            size = sizes[j]
            _flush(weight[u, j, :2*size], products[u, j, :2*size])
            for s in range(2*size):
                weight[u, j, s] += unary[u, order[j], int(s >= size)]
    return weight, base, split


@njit
def _posterior(q, gl, bg, observed, code, width):
    """Return conditional marginals, auxiliary residual and number of
    factors split across groups. Zero splits gives a full contraction.
    """
    k = code[-1]
    sample = np.zeros(len(q), np.bool_)
    w = np.empty((k+1, k+1))
    signs = np.arange(k)
    identified = np.zeros(k, np.bool_)
    fields = np.zeros(k)
    links = np.zeros((k, k))
    proposal = np.empty((len(q), 3))
    strength = np.zeros_like(links)
    distance = np.zeros_like(links)
    for n in range(len(q)):
        if not _used(observed[n], gl[n]):
            continue
        _fold(q[n], code, w)
        if not _orientation(w, gl[n], bg[n], signs, identified):
            continue
        sample[n] = True
        shared = _split(w)
        if shared[-1] > 0.:
            role = shared[-1]*w[:k].sum(axis=1)
            for i in range(k):
                for j in range(i):
                    contact = min(role[i], role[j])
                    distance[i, j] += contact
                    strength[i, j] = strength[j, i] = max(strength[i, j], contact)
            g = gl[n]-gl[n].max()
            mean = _common(k, -1, shared, g, bg[n])
            proposal[n] = np.logaddexp(mean, g+math.log(shared[-1]))
            law, _, linear = _evidence(proposal[n], bg[n], k)
            field, edge = _project(w, law, linear)
            fields += field
            links += edge
    plan = _plan(strength, distance, width)
    # An excluded positive contact occurs iff some sample must split.
    # Only then can auxiliary odds affect a result. The projection
    # shares the same folded inputs as graph construction.
    total, messages, residual = fields, links, 0.
    if np.any((strength > 0.) & ~plan[0]):
        messages, total, residual = _messages(fields, links)
    tails = np.full((k, 2), -np.inf)
    columns = _columns(k, plan[4].max())
    split = 0
    for lo in range(0, k+1, columns):
        # The positive products expire before the count table is allocated.
        weight, base, split = _count_tile(q, gl, bg, code, sample, plan, fields,
                                          links, messages, total, proposal, lo, min(k+1, lo+columns))
        for u in range(len(base)):
            _contract(plan, lo+u, weight[u], base[u], tails)
    probability = _probabilities(tails)
    directed = np.zeros(k, np.bool_)
    for i in range(k):
        directed[signs[i]] |= identified[i]
    probability[~directed[signs]] = .5
    return probability, residual, split


@njit
def _support(q, gl, bg, code, observed, p):
    """Challenge bits with opposite calls and a one-copy dropout.

    Holding the partner marginal fixed, compare the two alleles. Terms
    not carrying the queried name cancel. Count a favourable individual
    at most once, using the original flank exposure. A lone homozygous
    observation cannot distinguish the named allele from allele loss.
    A convincing heterozygote can, when both copies are assigned and
    the partner has two independent homozygous witnesses.
    """
    k = len(p)
    w = np.empty((k+1, k+1))
    support = np.zeros(k)
    votes = np.zeros(k, np.int64)
    anchors = np.zeros(k, np.int64)
    opposite = np.zeros((k, k), np.bool_)
    for n in range(len(q)):
        if not _used(observed[n], gl[n]):
            continue
        _fold(q[n], code, w)
        likelihood, _, scaled = _evidence(gl[n], bg[n], k)
        heterozygote = gl[n, 1] - max(gl[n, 0], gl[n, 2]) >= _LOG_ODDS
        for i in range(k):
            if abs(p[i]-.5) <= _ROUNDING:
                continue
            bit = int(p[i] > .5)
            carrier = w[i, i] + w[i, k]
            ref = _weighted(likelihood[0], likelihood[3], w[i, i], w[i, k], scaled)
            alt = _weighted(likelihood[2], likelihood[4], w[i, i], w[i, k], scaled)
            for j in range(k):
                if i == j or w[i, j] == 0.:
                    continue
                carrier += w[i, j]
                pair = _units(w[i, j], scaled)
                a = _weighted(likelihood[0], likelihood[1], 1.-p[j], p[j], scaled)
                b = _weighted(likelihood[1], likelihood[2], 1.-p[j], p[j], scaled)
                ref = _add(ref, _mul(pair, a, scaled), scaled)
                alt = _add(alt, _mul(pair, b, scaled), scaled)
                if heterozygote and w[i, j] >= 1.-WITHHOLD:
                    if (p[j] if bit == 0 else 1.-p[j]) >= 1.-WITHHOLD:
                        opposite[i, j] = True
            contrast = _log(alt, scaled) - _log(ref, scaled)
            if carrier > _ROUNDING and contrast*(2*bit-1) > _ROUNDING:
                support[i] += carrier
                if carrier > .5 + _ROUNDING:
                    votes[i] += 1
                    if gl[n, 2*bit] > max(gl[n, 1], gl[n, 2-2*bit]) + _ROUNDING:
                        anchors[i] += 1
    replicated = (votes >= 2) | (support >= 2. - _ROUNDING)
    witness = replicated.copy()
    for i in range(k):
        for j in range(k):
            if opposite[i, j] and anchors[j] >= 2 and votes[i]:
                witness[i] = True
    return support, witness, replicated


@njit(cache=True, nogil=True)
def _refit(q, gl, background, observed, owner, first, stop, calls, alt, support, witness, replicated):
    splits = np.zeros(stop-first, np.int64)
    residual = np.zeros(stop-first)
    a = first
    while a < stop:
        code = _aliases(owner[a])
        k = code[-1]
        room = _width(k)
        b = a+1
        if room == k:
            # Scores and running products together occupy at most
            # 1 MiB. The basis requires the same aliases throughout.
            limit = min(stop, a + max(1, _TABLE_BYTES//(16 << k)))
            while b < limit and (_aliases(owner[b]) == code).all():
                b += 1
            probability = _joint(q, gl, background, observed, code, a, b)
        else:
            probability = np.empty((1, k))
            p, residual[a-first], splits[a-first] = _posterior(
                q, gl[:, a], background[:, a], observed[:, a], code, room)
            probability[0] = p
        for t in range(a, b):
            p = probability[t-a]
            mass, eligible, independent = _support(q, gl[:, t], background[:, t], code, observed[:, t], p)
            for i in range(len(code)-1):
                row = code[i]
                alt[i, t] = p[row]
                support[i, t] = mass[row]
                witness[i, t] = eligible[row]
                replicated[i, t] = independent[row]
                certain = max(p[row], 1.-p[row]) >= 1.-WITHHOLD
                calls[i, t] = int(p[row] > .5) if eligible[row] and certain else -1
        a = b
    return splits, residual


def _tile_sites(samples, founders):
    return max(1, _TILE_CELLS // max(1, samples+founders))


def scratch_bytes(samples, founders, span):
    """One ordered refresh job, including its input through completion."""
    width = founders+1
    # Separate jobs can own different pair buffers with a final neutral row.
    pairs = 8*(samples+1)*width**2
    # The two gathered triples and contiguous copies need 96 bytes per
    # sample cell. Include masks and the per-sample proposal. Per owner
    # cell a pooled fit can retain the first result and comparison rows.
    rows = samples+founders
    cells = min(rows*span, max(rows, _TILE_CELLS))
    if _width(founders) == founders:
        # All smaller alias counts fit too. Score and product share a
        # cap, and four basis rows coexist with the folded pair matrix.
        words = 1 << founders
        tables = min(_TABLE_BYTES, 16*span*words) + 32*words + 8*width**2
    else:
        # The ratio table, two rolling rows and advance use at most
        # (1 + 3/(K+1)) tables. One half-table of weights stays live.
        # For K >= 14 these fit 7/4 tables. Allow six graph planes,
        # five for unary products and shifts, five for the folded law
        # and exterior, plus eight for small arrays and the one-word
        # floor at large widths. Include any smaller alias problem.
        tables = 7*_TABLE_BYTES//4 + max(_TABLE_BYTES//4, 24*8*width**2)
    # A signed check reuses the lane after the omitted-site fit.
    # One partial K-vector per site and square-root suffix checkpoints
    # coexist with the current positive sums, role transfers and aliases.
    chunk = max(1, math.isqrt(span))
    planes = chunk + (span+chunk-1)//chunk + 24
    return max(pairs + 128*cells + tables, 8*(planes*width**2 + span*width))


def refit(q, log_ratio, background, observed, owner, *, map_work=map):
    """Refit one omitted interval with common flanking probabilities.

    q[N,K+1,K+1] contains ordered pair probabilities, unexplained last.
    Supply corrected log likelihood ratios and cohort dosage background
    [N,L,3], with observed[N,L] masking unavailable or omitted samples.
    Equal integer owner labels [K] or [L,K] share one allele at that site.
    Distinct labels can test a proposed separation of a duplicated row.
    New [K,L] allele arrays and [L] diagnostics. The caller owns the work map.

    Per site O(N K² + K³ log(K+1)) work including graph construction.
    The full sum costs O(N 2^K) where 2^K <= K³ bit_length(K) or K=1.
    This implies K <= 13, hence 2^K <= 49 K² on that branch.
    Private scratch O(N + K²) per concurrent tile, excluding the
    shared carrier probabilities. No sample-by-assignment table.
    No state survives across sites. Conditioning on estimated flanks does
    not remove the selection effects of the original assembly.
    """
    q = _view(q, np.float64)
    gl = _view(log_ratio, np.float64)
    background = _view(background, np.float64)
    observed = _view(observed, np.bool_)
    n, length = observed.shape
    k = q.shape[1]-1
    if (q.shape != (n, k+1, k+1) or gl.shape != (n, length, 3) or background.shape != gl.shape
            or np.shape(owner) not in ((k,), (length, k))):
        raise ValueError("expected aligned pair, dosage, observation and owner axes")
    owner = _view(np.broadcast_to(owner, (length, k)), np.int64)
    shape = k, length
    result = SiteRefit(np.empty(shape, np.int8), np.empty(shape), np.empty(shape),
                       np.empty(shape, bool), np.empty(shape, bool), np.empty(length, np.int64), np.empty(length))
    step = _tile_sites(n, k)

    def fit(first):
        stop = min(length, first+step)
        splits, residual = _refit(q, gl, background, observed, owner, first, stop, result.calls,
                                 result.alt_probability, result.support, result.witness, result.replicated)
        result.split_factors[first:stop] = splits
        result.message_residual[first:stop] = residual

    for _ in map_work(fit, range(0, length, step)):
        pass
    return result


@dataclass(frozen=True)
class Refreshed(SiteRefit):
    """Proposed replacements, never inputs to LocalContext.witness.

    split[K,L] marks original aliases with independently supported
    disagreement. disputed[K,L] marks unresolved copies which must not
    inherit a shared call. Coordinates concatenate the discovery blocks.
    Keep original local evidence separately, including when a target has
    no usable context and all its conditional calls are withheld.
    """

    split: np.ndarray
    disputed: np.ndarray
    # Signed conditional ALT estimate on a final projection only.
    # NaN marks no test. Among tied fits keep the least favourable.
    conditioned: np.ndarray | None = None


def _guards(bp, reach, grid):
    """Expand each omitted discovery block by the sample's measured reach.

    Entire adjacent bins that can share a molecule are also omitted.
    Search by physical bases, leaving propagation to the working map.
    """
    if not np.any(reach):
        return None
    left = bp[grid.starts]
    right = bp[np.r_[grid.starts[1:], len(bp)]-1]
    bounds = np.empty((len(reach), len(grid.spans), 2), np.int64)
    bounds[:, :, 0] = np.searchsorted(right, left[grid.spans[:, 0]] - reach[:, None])
    bounds[:, :, 1] = np.searchsorted(left, right[grid.spans[:, 1]-1] + reach[:, None], side="right")
    return bounds


def _outside_labels(paths, spans, guards):
    """Group exact path histories with the entire target interval erased.

    The two directions accumulate equivalence classes of prefixes and
    suffixes. Extend a class with the next label only after recording
    the outside prediction. Neighboring bins excluded for everyone
    cannot distinguish slots either. O(B K log K) work and O(H K)
    storage for B bins in H blocks, with no per-target chromosome scan.
    """
    starts, stops = spans.T if guards is None else (guards[:, :, 0].max(axis=0),
                                                    guards[:, :, 1].min(axis=0))
    result = np.empty((len(spans), paths.shape[1]), np.int64)

    def extend(previous, labels):
        return np.unique(np.stack((previous, labels)), axis=1, return_inverse=True)[1]

    # Both interval boundaries are monotone. Each partial class depends
    # on its predecessor, including on map plateaus and overlapping guards.
    prefix = np.zeros(paths.shape[1], np.int64)
    first = 0
    for h, start in enumerate(starts):
        for row in paths[first:start]:
            prefix = extend(prefix, row)
        result[h] = prefix
        first = start
    suffix = np.zeros_like(prefix)
    last = len(paths)
    for h in range(len(stops)-1, -1, -1):
        for row in paths[stops[h]:last][::-1]:
            suffix = extend(suffix, row)
        result[h] = extend(result[h], suffix)
        last = stops[h]
    return result


def _splits(group, calls):
    """A local label splits only when both alleles have a witness."""
    ref = np.zeros_like(calls, dtype=bool)
    alt = np.zeros_like(ref)
    np.logical_or.at(ref, group, calls == 0)
    np.logical_or.at(alt, group, calls == 1)
    return (ref & alt)[group]


def _refresh(q, log_ratio, background, observed, owners, exterior, failure):
    """Every path may have its own bit, even inside shared flanks.

    A repeated target label is the very hypothesis under test. Only
    identical exterior histories can pool carriers, and then only when
    every free marginal already supports the same allele. Keep those
    marginals unchanged. A group fit can supply carrier support but
    cannot impose identity on a locked heterozygote.
    """

    def fit(labels):
        proposed = refit(q, log_ratio, background, observed, labels)
        # Aliased slots share one posterior bit and one redraw chance.
        _, rows, index = np.unique(labels, return_index=True, return_inverse=True)
        p = proposed.alt_probability
        p[:] = _calibrated(p[rows], failure)[index]
        proposed.calls[np.maximum(p, 1.-p) < 1.-WITHHOLD] = -1
        blind = redraw_share(failure, len(rows)) == 1.
        proposed.witness[:, blind] = False
        proposed.replicated[:, blind] = False
        proposed.support[:, blind] = 0.
        return proposed

    proposal = fit(np.arange(len(owners)))
    shared = np.bincount(exterior)[exterior, None] > 1
    if shared.any():
        p = proposal.alt_probability
        lo, hi = np.ones_like(p), np.zeros_like(p)
        np.minimum.at(lo, exterior, p)
        np.maximum.at(hi, exterior, p)
        agree = shared & ((lo[exterior] >= 1.-WITHHOLD) | (hi[exterior] <= WITHHOLD))
        if agree.any():
            pooled = fit(exterior)
            # A neighbouring marker can be the reason this tile needed
            # pooling. Count only the sites eligible for a shared witness.
            check = agree.any(axis=0)
            proposal.split_factors[check] += pooled.split_factors[check]
            proposal.message_residual[check] = np.maximum(proposal.message_residual[check],
                                                          pooled.message_residual[check])
            use = agree & (pooled.calls >= 0) & (pooled.calls == (p > .5))
            proposal.calls[use] = pooled.calls[use]
            # The pooled label cannot certify a second carrier for
            # any particular owner. Retain the free replication mask.
            proposal.witness[use] = True
            proposal.support[use] = pooled.support[use]

    # Inspect the original target labels only to identify replacements
    # that disagree with their shared row or have no supported owner.
    _, group = np.unique(owners, return_inverse=True)
    split = _splits(group, proposal.calls)
    repeated = np.bincount(group)[group, None] > 1
    disputed = (shared | repeated) & (proposal.calls < 0) & observed.any(axis=0)
    return proposal, split, disputed


def _omissions(data, blocks, grid, panel, map_work, intervals=None, *, flanks=False):
    """Refit the selected paths using their pairs outside each omitted span."""
    indices = np.concatenate([b.indices for b in blocks])
    k = len(panel.frequency)
    shape = k, len(indices)
    result = Refreshed(np.full(shape, -1, np.int8), np.full(shape, .5), np.zeros(shape),
                       np.zeros(shape, bool), np.zeros(shape, bool), np.zeros(len(indices), np.int64),
                       np.zeros(len(indices)), np.zeros(shape, bool), np.zeros(shape, bool))
    if len(blocks) == 1:
        return result, None
    guards = _guards(data.bp[indices], data.reach_bp, grid)
    exterior = _outside_labels(panel.paths, grid.spans, guards)
    block_id = np.repeat(np.arange(len(grid.spans)), np.diff(grid.spans).ravel())
    messages = grid.messages(panel, spans=grid.spans, guards=guards, flanks=flanks)
    cavity = messages.cavity
    failure = np.concatenate([b.selected.failure_probability for b in blocks])
    p = np.r_[(1.-grid.mass)*panel.frequency, grid.mass]
    neutral = np.outer(p, p)
    stops = np.r_[grid.starts[1:], len(indices)]
    # The ordered map bounds outstanding bins. All tiles of one bin
    # share its N × (K+1)² pair buffer.
    step = _tile_sites(len(cavity), k)
    targets = range(len(stops)) if intervals is None else (b for a,z in intervals for b in range(a,z))

    def tiles():
        for b in targets:
            first, stop = grid.starts[b], stops[b]
            q = _view(cavity[:, b], np.float64)
            anchored = np.max(np.abs(q-neutral), axis=(1, 2)) > _ROUNDING
            if anchored.any():
                for start in range(first, stop, step):
                    yield q, anchored, b, slice(start, min(stop, start+step))

    def refresh(tile):
        q, anchored, b, out = tile
        positions = indices[out]
        seen = data.observed[:, positions] & anchored[:, None]
        update, split, disputed = _refresh(q, data.log_ratio[:, positions], data.background[:, positions],
                                           seen, panel.paths[b], exterior[block_id[b]], failure[out])
        result.calls[:, out] = update.calls
        result.alt_probability[:, out] = update.alt_probability
        result.support[:, out] = update.support
        result.witness[:, out] = update.witness
        result.replicated[:, out] = update.replicated
        result.split_factors[out] = update.split_factors
        result.message_residual[out] = update.message_residual
        result.split[:, out] = split
        result.disputed[:, out] = disputed

    for _ in map_work(refresh, tiles()):
        pass
    return result, replace(messages, cavity=None) if flanks else None


def feedback(data, blocks, grid, panel, *, map_work=map):
    """Re-estimate target content from read-excluded flanks and target reads.

    Blocks follow grid.spans and have absolute retained indices. Paths
    use local row labels per bin. The fitted path and redraw frequencies
    are held fixed. Each conditional update replaces the previous one.
    Compare alternatives on the original observations, never by adding
    the refit as independent evidence. Return a Refreshed on K × L.
    """
    return _omissions(data, blocks, grid, panel, map_work)[0]


def challenge(data, blocks, grid, panel, *, map_work=map):
    """Compare ordinary and tract-wide revisions for selection and release.

    If both flanks point away from an inferred detour, omitting just one
    block can use the rest of the same error to confirm it. Enlarge the
    nominated tract to complete discovery blocks. Keep the original grid
    for scoring, including all physical within-block source transitions.
    """
    from .path_revision import compare

    from .path_tract import omissions

    # A return needs two contradicted blocks and two exterior anchors.
    wide = len(blocks) >= 4
    ordinary, messages = _omissions(data, blocks, grid, panel, map_work, flanks=wide)
    groups = omissions(grid, panel, messages) if wide else ()
    del messages
    joint = None
    spans = tuple((int(grid.spans[a,0]), int(grid.spans[b-1,1])) for a,b in groups)
    if spans:
        starts = np.ones(len(grid.spans), bool)
        for a,b in groups:
            starts[a+1:b] = False
        cuts = grid.spans[starts,0]
        partition = np.column_stack((cuts, np.r_[cuts[1:], len(grid.rows)]))
        joint, _ = _omissions(data, blocks, replace(grid, spans=partition), panel, map_work, spans)
    return compare(data, blocks, grid, panel, ordinary, joint, spans)
