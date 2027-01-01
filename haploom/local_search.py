"""One search over distinct, unordered local founder sequences.

A candidate has binary rows. A row's unknown allele is a *shared*
hypothesis, so a bit update changes all its occurrences together.
Missingness, carrier witnesses and conditional release are decided later.
The candidate objective sums over copying paths, profiles frequencies and
adds an explicit count and sequence code. It ranks visited explanations.
Neither the score nor its margin is a calibrated posterior probability.
"""

import math
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import chain, combinations, product

import numpy as np
from numba import njit
from scipy.special import expit, logsumexp, softmax

from ._arrays import readonly
from .local import _FRONTIER_BAND, _INDEPENDENT, WITHHOLD, LargerPanel, LocalBlock
from .local_copy import PSEUDOCOUNT, _STEPS, _TOL, _endpoint, _inspect, _stripes, fit_frequency
from .local_sweep import _LOG_EPS, _LOG_TWO, _add


@dataclass(frozen=True)
class LocalCandidate:
    """One latent panel [K,L] and named-copy frequencies [K] in row order.

    Scores are in nats. frequency_prior is relative to the density at
    uniform frequency within this K. Release fills loss_ambiguous on
    each tied leader where the evidence admits loss of another sequence.
    separation is the least support for keeping the differences between
    two rows rather than erasing one at all their distinguishing sites.
    Rejected profiles stay in the archive with an objective of −infinity.
    """

    panel: np.ndarray
    frequency: np.ndarray
    log_likelihood: float
    count_prior: float
    sequence_prior: float
    frequency_prior: float
    objective: float
    converged: bool
    origin: str
    loss_ambiguous: np.ndarray | None = None
    separation: float = math.inf
    unsupported: tuple[int, ...] = ()
    sequence_adjustment: float = 0.
    profiled_rows: int = 0  # Observation modes in a winning loss explanation.
    phase_peer: np.ndarray | None = None  # partner + 1, 0 certain, −1 multiple partners
    labels: tuple[int, ...] = ()  # observed mode → named row after projection
    mode_source: int = -1  # index of the price-setting observation panel

    @property
    def phase_ambiguous(self):
        return None if self.phase_peer is None else self.phase_peer != 0

    @property
    def distinguishable(self):
        return not self.unsupported

    @property
    def intact(self):
        return (self.log_likelihood + self.count_prior + self.sequence_prior +
                self.frequency_prior + self.sequence_adjustment)


@dataclass(frozen=True)
class PanelSearch:
    """Candidates in objective order, ties first. No claim of global optimality.

    by_count[k] is the best eligible fitted score at k, or −inf if none qualifies.
    omitted counts recorded screening events. No exhaustive panel count is available.
    Stop describes the exploration, distinct from frequency convergence.
    """

    candidates: tuple[LocalCandidate, ...]
    by_count: np.ndarray
    tied: int
    omitted: tuple[tuple[str, int], ...]
    evaluations: int
    stop: str
    count_limit: int = 0
    unresolved_bound: float = -math.inf


def _without_each(joint):
    """Log mass of all directed pairs avoiding each index in both slots."""
    # Exclude a row by adding the prefix and suffix. Then remove the
    # matching column. Subtraction would lose tiny remaining alternatives.
    kept = np.full_like(joint, -np.inf)
    kept[..., 1:, :] = np.logaddexp.accumulate(joint[..., :-1, :], axis=-2)
    tail = np.logaddexp.accumulate(joint[..., :0:-1, :], axis=-2)
    np.logaddexp(kept[..., :-1, :], tail[..., ::-1, :], out=kept[..., :-1, :])
    rows = np.arange(joint.shape[-1])
    kept[..., rows, rows] = -np.inf
    return logsumexp(kept, axis=-1)


def _row_mass(panel, context):
    k, length = panel.shape
    return np.full(k, -length * math.log(2.)) if context is None else context.log_mass(panel)


def sequence_prior(panel, context=None):
    """Log probability of an unordered set of distinct binary rows.

    Draw each sequence independently from the same normalized law. Every
    ordering has the same probability. No row can subsidize another.
    """
    return math.lgamma(len(panel)+1) + math.fsum(_row_mass(panel, context))


def _sequence_score(log_mass, odds):
    """Conditional information cost with no reward for unoccupied labels.

    Relative to the modal bit, both alleles have log mass
    log(1 + exp(-abs(odds))). Approximate each row by summing these
    terms. Put the most informative rows first. The r-th can recover
    log(r) for row permutations, at most the cost of that row. This
    is the minimum score over subsets, computed by sorting the rows.
    Holding the other scores fixed, adding a row cannot improve it.
    It is a regularizer, not a normalized probability over panels.
    """
    mass = np.sort(log_mass + np.logaddexp(0., -np.abs(odds)).sum(axis=1))
    return float(np.minimum(0., mass + np.log(np.arange(1, len(mass)+1))).sum())


def prior_odds(panel, context=None):
    """Conditional ALT vs REF log odds for each bit at fixed row labels.

    Only that row's probability changes. A full panel refit collapses
    duplicate rows and accounts for any resulting count change.
    """
    if context is None:
        return np.zeros(panel.shape)
    delta = context.flip_log_mass(panel) - context.log_mass(panel)[:, None]
    return (1. - 2.*panel)*delta


def component_odds(panel, members, context=None):
    """Independent external support for each joint reversal in nats.

    members[site, proposal, row] can include nested groups. Each proposal
    compares the current panel with flipping all its members at that site.
    Similarity to other inferred rows cannot orient a shared component.
    """
    if context is None:
        return np.zeros(members.shape[:2])
    gain = context.log_mass(panel)[:, None] - context.flip_log_mass(panel)
    return np.einsum("lck,kl->lc", members, gain)


def _canonical(panel, length):
    rows = np.asarray(panel)
    if (rows.ndim != 2 or rows.shape[1] != length or len(rows) == 0 or
            not np.all((rows == 0) | (rows == 1))):
        raise ValueError("a latent panel needs distinct binary sequences on the block sites")
    # Binary int8 rows have the same order as their bytes. Avoid
    # constructing a structured dtype with one field per site.
    rows = rows.astype(np.int8, copy=False)
    positions = {row.tobytes(): i for i, row in enumerate(rows)}
    return rows[[positions[key] for key in sorted(positions)]]


@dataclass(frozen=True)
class _Proposal:
    """Private search state. Only the later frequency fit can be released."""

    panel: np.ndarray
    frequency: np.ndarray
    objective: float
    origin: str


def _priors(panel, context):
    k = len(panel)
    return -math.log(k * (k + 1)), sequence_prior(panel, context)


def _propose(block, panel, mass, context, origin):
    """Rank proposed words with a forward pass at equal frequencies.

    The two end labels summarize occupancy after seeing the entire
    block. Their totals are the draw counts on a constant map. With
    recombination they omit displaced labels, so the adjustment is a
    heuristic for search only. Every finalist fits the actual redraws.
    """
    k = len(panel)
    scores, end = _endpoint(block, panel, mass)
    likelihood = math.fsum(scores*block.weights)
    w = end + PSEUDOCOUNT
    f = w / w.sum()
    value = likelihood + float(w @ np.log(k*f)) + sum(_priors(panel, context))
    return _Proposal(panel, f, value, origin)


def _contenders(candidates, by_count):
    """Keep each count's leaders, including ties, and close alternatives."""
    best = by_count.max()
    for c in candidates:
        if not math.isfinite(c.objective):
            continue
        peak = by_count[len(c.panel)]
        if best - c.objective <= _FRONTIER_BAND or peak - c.objective <= _tie(peak):
            yield c


def _endpoint_groups(width):
    """Disjoint start/end rectangles, with a common core or a single event.

    For each accepted rectangle neither end can vary by more than half
    the mandatory core. Thus the longest tract is at most twice the
    shortest. Splitting both axes symmetrically preserves reflection.
    Only neighbours of the diagonal subdivide at the next scale. This
    gives O(width) rectangles and O(width log width) total span.
    """
    def halves(a, b):
        if a == b:
            return ((a, a),)
        side = (b-a+1)//2
        centre = ((a+side, b-side),) if a+side <= b-side else ()
        return ((a, a+side-1), *centre, (b-side+1, b))

    def split(a, b, c, d):
        if d < a:
            return
        if (a == b and c == d) or c-b+1 >= 2*max(b-a+1, d-c+1):
            yield a, b, c, d
            return
        for first, last in halves(a, b):
            for begin, end in halves(c, d):
                yield from split(first, last, begin, end)

    return np.asarray(list(split(0, width-1, 0, width-1)), dtype=np.int64)


@njit(cache=True, nogil=True)
def _radius_bounds(first, stop, geometry, counts, terms, lower, upper):
    """Enclose every footprint at a site before visiting its endpoints.

    Radius is the farther endpoint's distance in marker indices. For
    r ≤ radius < 2r the interval covers r sites on at least one side
    and at most 4r−1 sites in total. Pool across all libraries before
    taking extrema over radii. The first column is the singleton.
    """
    offsets, ranges, weights, full = geometry
    k, n, width = terms.shape
    levels = 1
    while 1 << levels < width:
        levels += 1
    lo = np.empty((k, levels+1))
    hi = np.empty_like(lo)
    for t in range(first, stop):
        lo.fill(0.)
        hi.fill(0.)
        for i in range(n):
            w = full[i, t]
            if w >= 1.:
                continue
            for j in range(k):
                if math.isfinite(terms[j, i, t]):
                    delta = terms[j, i, t]*(1./w - 1.)
                    lo[j, 0] += delta
                    hi[j, 0] += delta
            for h in range(1, levels+1):
                r = 1 << (h-1)
                if r > max(t, width-1-t):
                    break
                left = right = 1.
                for p in range(offsets[t], offsets[t+1]):
                    a, b, lag = ranges[p]
                    if a < t:
                        begin = max(t-r, a)
                        if begin < b:
                            left += weights[i, lag]*(counts[i, b]-counts[i, begin])
                    else:
                        end = min(t+r+1, b)
                        if a < end:
                            right += weights[i, lag]*(counts[i, end]-counts[i, a])
                small = min(left if t >= r else np.inf, right if t+r < width else np.inf)
                big = min(1./w, 4*r-1)
                x, y = 1./(w*small)-1., 1./(w*big)-1.
                for j in range(k):
                    v = terms[j, i, t]
                    if math.isfinite(v):
                        lo[j, h] += min(v*x, v*y)
                        hi[j, h] += max(v*x, v*y)
        for j in range(k):
            lower[j, t] += lo[j].min()
            upper[j, t] += hi[j].max()


@njit
def _footprint_bounds(a, b, c, d, geometry, count, terms, pooled, lower, upper):
    """For an included site t the footprint must cover t and [b,c].

    It cannot extend past [a,d]. A site and each observed neighbour
    already share the full-block weight used in _contrast.
    """
    offsets, ranges, weights, full = geometry
    for t in range(a, d+1):
        lower[t] = upper[t] = pooled[t]
    for i in range(len(full)):
        for t in range(a, d+1):
            w = full[i, t]
            if w >= 1. or not math.isfinite(pooled[t]):
                continue
            wide = core = 1.
            for p in range(offsets[t], offsets[t+1]):
                start, stop, lag = ranges[p]
                lo, hi = max(a, start), min(d+1, stop)
                if lo < hi:
                    wide += weights[i, lag]*(count[i, hi]-count[i, lo])
                    lo, hi = max(lo, min(t, b)), min(hi, max(t, c)+1)
                    if lo < hi:
                        core += weights[i, lag]*(count[i, hi]-count[i, lo])
            v = terms[i, t]
            x, y = v*(1./(wide*w)-1.), v*(1./(core*w)-1.)
            lower[t] += min(x, y)
            upper[t] += max(x, y)


@njit
def _region_mass(total, lower, upper, depth, a, b, c, d):
    """Upper mass covering each site, lower mass by start and by end."""
    work = np.empty(d-a+1)
    for mode in range(2):
        inner, starts, ends = total[mode]
        up = down = -np.inf
        for t in range(a, d+1):
            if t <= b:
                up = np.logaddexp(up, 0.)
                down = np.logaddexp(down, 0.)
            addition = depth[t] if mode else 0.
            up += upper[t] + addition
            down += lower[t] + addition
            work[t-a] = up
            if t >= c:
                ends[t] = np.logaddexp(ends[t], down)
        up = down = -np.inf
        for t in range(d, a-1, -1):
            if t >= c:
                up = np.logaddexp(up, 0.)
                down = np.logaddexp(down, 0.)
            inner[t] = np.logaddexp(inner[t], up + work[t-a])
            addition = depth[t] if mode else 0.
            up += upper[t] + addition
            down += lower[t] + addition
            if t <= b:
                starts[t] = np.logaddexp(starts[t], down)


@njit(cache=True, nogil=True)
def _interval_bound(pooled, depth, units, lower, upper, geometry, counts, terms, groups):
    """Upper conditional and joint loss probabilities on all intervals.

    Each source has prior odds 1/units of one event, uniform endpoints.
    Outside means no event, ending earlier or starting later. Using
    upper mass inside and lower mass outside gives a conservative risk.
    When the two bounds agree this is the exact interval sum.
    """
    width = len(pooled)
    total = np.full((2, 3, width), -np.inf)
    if not len(groups):
        _region_mass(total, lower, upper, depth, 0, width-1, 0, width-1)
    for a, b, c, d in groups:
        _footprint_bounds(a, b, c, d, geometry, counts, terms, pooled, lower, upper)
        _region_mass(total, lower, upper, depth, a, b, c, d)
    prior = math.log(units*width*(width+1)/2)
    for mode in range(2):
        inner, starts, ends = total[mode]
        left = prior
        for t in range(width):
            left, ends[t] = np.logaddexp(left, ends[t]), left
        right = -np.inf
        for t in range(width-1, -1, -1):
            ends[t] = np.logaddexp(ends[t], right)
            right = np.logaddexp(right, starts[t])
    inside, outside = total[0, 0], total[0, 2]
    result = np.empty(width)
    for t in range(width):
        both = np.logaddexp(inside[t], total[1, 0, t])
        other = np.logaddexp(outside[t], total[1, 2, t])
        result[t] = max(inside[t] - np.logaddexp(inside[t], outside[t]),
                        both - np.logaddexp(both, other))
    return result


def _intervals(contrasts, units, depth, geometry=_INDEPENDENT, terms=None, map_work=map):
    """Refine only where the shared-read bound cannot certify release."""
    k, width = contrasts.shape
    lower, upper = contrasts.copy(), contrasts.copy()
    if terms is None:
        counts = np.empty((0, 0), np.int32)
        terms = np.empty((k, 0, 0))
    else:
        counts = np.zeros((terms.shape[1], width+1), np.int32)
        np.cumsum(geometry[-1] < 1., axis=1, dtype=np.int32, out=counts[:, 1:])

        def measure(first, stop):
            _radius_bounds(first, stop, geometry, counts, terms, lower, upper)

        _stripes(map_work, terms.shape[1], width, measure)
    result = np.empty_like(contrasts)

    def score(i):
        result[i] = _interval_bound(contrasts[i], depth[i], units, lower[i], upper[i],
                                    geometry, counts, terms[i], groups)

    groups = np.empty((0, 4), np.int64)
    for _ in map_work(score, range(k)):
        pass
    if counts.size:
        refine = np.flatnonzero(result.max(axis=1) >= math.log(WITHHOLD) - _ROUNDING)
        if len(refine):
            groups = _endpoint_groups(width)
            for _ in map_work(score, refine):
                pass
    return result


@njit(cache=True, nogil=True, fastmath={"contract", "reassoc"}, error_model="numpy")
def _yield_support(y, mean, keep, margins, raw, terms, full):
    """Localize yield and enclose every profile containing a subset of these sites.

    Before restoring library totals, the depth log ratio is additive
    over sites. Restoring a library scales its exposure by exp(s).
    By Jensen the gain is at most s times the difference between
    its actual and predicted count before this normalization.
    """
    rows, columns, base = margins
    width = len(columns)
    support = np.zeros(width)
    changed = np.zeros(width)
    low, high = raw.copy(), raw.copy()
    for n in range(len(rows)):
        for t in range(width):
            if y[n, t] > 0.:
                support[t] += y[n, t]*math.log(keep[n, t])
            changed[t] += mean[n, t]*keep[n, t]
            # At most the entire downweight from read sharing can
            # be removed. Allow either sign independently per cell.
            if terms.size and full[n, t] < 1. and math.isfinite(raw[t]):
                extra = terms[n, t]*(1./full[n, t] - 1.)
                low[t] += min(0., extra)
                high[t] += max(0., extra)
    depth = support.copy()
    for t in range(width):
        if columns[t] > 0. and changed[t] > 0.:
            depth[t] -= columns[t]*math.log(changed[t]/base[t])
    upper = depth.copy()
    for n in range(len(rows)):
        if rows[n] <= 0.:
            continue
        lost = existing = survivor = 0.
        for t in range(width):
            lost += mean[n, t]*(1.-keep[n, t])
            survivor += mean[n, t]*keep[n, t]
            if base[t] > 0.:
                existing += mean[n, t]*columns[t]/base[t]
        if lost <= 0.:
            continue
        # s = -log(1-lost/total) is convex. For the starting
        # residual use the chord through the largest possible loss.
        # For each affected site use the maximum scale on just
        # the positive change in residual at that site.
        if survivor <= 0.:
            upper.fill(math.inf)
            break
        end = math.log1p(lost/survivor)
        slope = end * (max(0., rows[n]-existing)/lost)
        for t in range(width):
            if changed[t] > 0.:
                prior = mean[n, t]*columns[t]/base[t]
                after = mean[n, t]*keep[n, t]*columns[t]/changed[t]
                upper[t] += slope*mean[n, t]*(1.-keep[n, t]) + end*max(0., prior-after)
    return support, depth, low, high, upper


@njit(cache=True, nogil=True)
def _loss_pairs(panel, low, high, upper, total):
    """Retain every possible maximum, objection and release dispute.

    One quarter of the unordered prior supports each directed
    technical loss. The other half also allows the physical extent.
    A pair can be omitted only if neither direction can reach the
    release margin or even this lower bound on the maximum.
    """
    k, length = panel.shape
    cap = np.full((k, k), -np.inf)
    best = -np.inf
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            first = length
            last = 0
            lower = score = depth = 0.
            for t in range(length):
                if panel[i, t] != panel[j, t]:
                    first = min(first, t)
                    last = t+1
                    lower += low[i, t]
                    score += high[i, t]
                    depth += upper[i, t]
            if first == length or score == -np.inf:
                continue
            best = max(best, lower-2.*_LOG_TWO)
            extent = 0.
            for t in range(first, last):
                extent += high[i, t] + upper[i, t]
            physical = np.logaddexp(score+depth, extent) - _LOG_TWO
            bound = np.logaddexp(score, physical) - _LOG_TWO
            cap[i, j] = math.inf if math.isnan(bound) else bound
    # This guard enlarges only the exact work, never a decision.
    cutoff = min(best, math.log(WITHHOLD/(1.-WITHHOLD))) - (1.+total)*_ROUNDING
    return np.triu(np.maximum(cap, cap.T) >= cutoff, 1)


@njit(fastmath={"contract", "reassoc"}, error_model="numpy")
def _profile_yield(common, selected, change):
    """Conditional log depth ratio after profiling library and site yield.

    Start with common exposure E. Multiply the affected means by the
    expected retained fraction under erasure. Restore each library's
    total, then condition both hypotheses on the observed total at each
    marker. The likelihood ratio is the sum of counts times log ratios
    of the resulting within-marker shares. One pass per margin.
    """
    mean, keep, support, rows, columns, base = common
    change.fill(0.)
    value = 0.
    # Work with surviving exposure directly. Subtracting a near-
    # complete loss from the total can round a rare partner down to zero.
    affected = np.zeros(len(base), np.bool_)
    for t in selected:
        value += support[t]
        affected[t] = True
    if not math.isfinite(value):
        return -math.inf
    for n in range(len(rows)):
        if rows[n] <= 0.:
            continue
        survives = 0.
        for t in range(len(base)):
            survives += mean[n, t] * (keep[n, t] if affected[t] else 1.)
        if survives <= 0.:
            return -math.inf
        value += rows[n] * (math.log(rows[n]) - math.log(survives))
        for t in range(len(base)):
            expected = mean[n, t] * (keep[n, t] if affected[t] else 1.)
            change[t] += (expected / survives) * rows[n]
    for t in range(len(base)):
        if columns[t] > 0.:
            if change[t] <= 0.:
                return -math.inf
            value -= columns[t] * (math.log(change[t]) - math.log(base[t]))
    return value


def _loss_layout(geometry, terms):
    """Contiguous library vectors for comparisons of two rows.

    The full weight is one on missing and unshared observations. Both
    have zero overlap to remove. This mask affects the adjustment only,
    since the unadjusted contribution is already in the pooled score.
    """
    offsets, ranges, weights, full = geometry
    active = np.ascontiguousarray(np.where(full < 1., full, 0.).T)
    return (offsets, ranges, readonly(weights.T, float), active), np.ascontiguousarray(terms.swapaxes(1, 2))


@njit(fastmath={"contract"}, error_model="numpy")
def _contrast(sites, pooled, geometry, terms, i, j):
    """Adjust both directions for sharing on the tested footprint only.

    A full weight w is 1/(1 + overlap). Removing neighbours of total
    mass d multiplies a retained contribution by 1/(1 - w*d). Only a
    site with w below one can belong to an overlapping observed pair.
    Use prefix counts on the excluded sites to find d in each lag bin.
    """
    left = right = 0.
    for t in sites:
        left += pooled[i, t]
        right += pooled[j, t]
    offsets, ranges, weights, full = geometry
    width = pooled.shape[1]
    if not len(offsets) or len(sites) == width:
        return left, right
    # Project the block's lag intervals onto the excluded positions.
    excluded = np.ones(width, np.bool_)
    excluded[sites] = False
    missing = np.flatnonzero(excluded)
    ranks = np.empty(width+1, np.int32)
    ranks[0] = 0
    for t in range(width):
        ranks[t+1] = ranks[t] + excluded[t]
    targets = np.empty(len(sites), np.int32)
    ends = np.empty(len(sites), np.int32)
    spans = np.empty_like(ranges)
    size = used = 0
    for t in sites:
        before = used
        for p in range(offsets[t], offsets[t+1]):
            a, b = ranks[ranges[p, 0]], ranks[ranges[p, 1]]
            if b > a:
                spans[used, 0] = a
                spans[used, 1] = b
                spans[used, 2] = ranges[p, 2]
                used += 1
        if used > before:
            targets[size] = t
            ends[size] = used
            size += 1
    if not size:
        return left, right
    # The endpoints are common to all libraries. Differencing the
    # prefix vectors counts the excluded observations in a lag bin.
    # An unshared cell has a zero multiplier and never needs a correction.
    n = full.shape[1]
    counts = np.empty((len(missing)+1, n), np.int32)
    counts[0, :] = 0
    for p in range(len(missing)):
        t = missing[p]
        for v in range(n):
            counts[p+1, v] = counts[p, v] + (full[t, v] > 0.)
    removed = np.empty(n)
    correction = np.zeros((2, n))
    start = 0
    for p in range(size):
        t = targets[p]
        removed.fill(0.)
        for q in range(start, ends[p]):
            a, b, lag = spans[q]
            for v in range(n):
                removed[v] += (counts[b, v] - counts[a, v]) * weights[lag, v]
        for v in range(n):
            d = full[t, v] * removed[v]
            if d > 0.:
                change = d / (1. - d)
                correction[0, v] += terms[i, t, v] * change
                correction[1, v] += terms[j, t, v] * change
        start = ends[p]
    for v in range(n):
        left += correction[0, v]
        right += correction[1, v]
    return left, right


@njit(cache=True, nogil=True)
def _pair_odds(i, j, panel, contrast, mean, keep, support, margins, geometry, terms, gain, span):
    """One unordered pair owns both directed losses and both extents."""
    rows, columns, base = margins
    selected = np.flatnonzero(panel[i] != panel[j])
    if not len(selected):
        return
    interval = np.arange(selected[0], selected[-1]+1)
    technical = _contrast(selected, contrast, geometry, terms, i, j)
    whole = technical
    if len(interval) != len(selected):
        whole = _contrast(interval, contrast, geometry, terms, i, j)
    change = np.empty(panel.shape[1])
    log_two = math.log(2.)
    for p in range(2):
        a, b = (i, j) if p == 0 else (j, i)
        if math.isfinite(technical[p]):
            common = mean, keep[a], support[a], rows, columns, base
            physical = technical[p] + _profile_yield(common, selected, change)
            if len(interval) != len(selected):
                extent = whole[p] + _profile_yield(common, interval, change)
                physical = np.logaddexp(physical, extent) - log_two
            gain[a, b] = np.logaddexp(technical[p], physical) - log_two
            if len(interval) != len(selected):
                # Probability mass of the whole-span component under
                # equal prior odds of intact and suppressed. The other
                # two loss components only contest the differences.
                span[a, b] = extent - 2*log_two - np.logaddexp(0., gain[a, b])


def _loss_odds(panel, contrast, y, mean, retained, margins, map_work=map, geometry=_INDEPENDENT, terms=None):
    """Exact competitors for count and allele decisions. Omitted pairs score −∞."""
    k = len(panel)
    if terms is None:
        geometry = _INDEPENDENT
        terms = np.empty((k, 0, 0))
    support, depth, low, high, upper = (np.empty_like(contrast) for _ in range(5))
    gain = np.full((k, k), -np.inf)
    span = np.full_like(gain, -np.inf)

    def row(i):
        support[i], depth[i], low[i], high[i], upper[i] = _yield_support(
            y, mean, retained[i], margins, contrast[i], terms[i], geometry[-1])

    for _ in map_work(row, range(k)):
        pass
    ii, jj = np.nonzero(_loss_pairs(panel, low, high, upper, float(margins[0].sum())))

    if not len(ii):
        return gain, depth, span
    shared, losses = _loss_layout(geometry, terms)

    def pair(p):
        _pair_odds(ii[p], jj[p], panel, contrast, mean, retained, support, margins, shared, losses, gain, span)

    for _ in map_work(pair, range(len(ii))):
        pass
    return gain, depth, span


def _loss_comparison(block, panel, contrast, fit):
    """Directional loss support shared by count inference and allele release."""
    bits = np.require(panel, np.int8, ("C", "W"))
    retained = fit.retained_depth
    if retained is None:
        # Likelihood-only inputs have no depth observations. Empty
        # library margins give every depth likelihood ratio one.
        k, width = bits.shape
        retained = np.empty((k, 0, width))
    counts, mean, margins = block.coverage
    return _loss_odds(bits, contrast, counts, mean, retained, margins, block.map_work,
                      block.loss_geometry, fit.weighted_loss)


def _erasures(opposed, frequency):
    """Keep sinks first and suppress only rows with direct witnesses.

    Visit strongly connected components in reverse topological order.
    Even a heavily used feeder cannot displace a terminal cycle. Within
    one component first minimize the remaining objections to a witness,
    then prefer occupation and direct support. Every column and row
    retires once, and each pass scans only O(K) scalar entries.
    """
    from scipy.sparse.csgraph import connected_components

    k = len(frequency)
    _, component = connected_components(opposed, directed=True, connection="strong")
    # Between components an arrow is a dependency. Count the live
    # exits by their source component so a single deletion can retire
    # all its incident edges without finding components again.
    cross = opposed & (component[:, None] != component)
    exits = np.zeros(k, int)
    np.add.at(exits, component, cross.sum(axis=1))
    degree, incoming = opposed.sum(axis=1), opposed.sum(axis=0)
    drop = np.zeros(k, bool)
    live = np.ones(k, bool)
    while live.any():
        eligible = live & (exits[component] == 0)
        group = eligible & (degree == degree[eligible].min())
        mass = frequency[group].max()
        group &= frequency >= mass - _tie(mass)
        witness = np.flatnonzero(group & (incoming == incoming[group].max()))[-1]
        done = live & opposed[:, witness]
        drop |= done
        done[witness] = True
        live[done] = False
        degree -= opposed[:, done].sum(axis=1)
        incoming -= opposed[done].sum(axis=0)
        np.add.at(exits, component, -cross[:, done].sum(axis=1))
        cross[:, done] = False
        np.add.at(exits, component[done], -cross[done].sum(axis=1))
        cross[done] = False
    return tuple(map(int, np.flatnonzero(drop)))


def _projection(opposed, gains, removed):
    """Named row for each mode. Every merge has a surviving direct witness."""
    live = np.delete(np.arange(len(gains)), removed)
    labels = np.empty(len(gains), int)
    labels[live] = np.arange(len(live))
    for i in removed:
        choices = opposed[i, live]
        support = gains[i, live]
        peak = support[choices].max()
        # Equivalent witnesses need no extra vote. The canonical
        # representative carries uncertainty at their differences.
        labels[i] = np.flatnonzero(choices & (support >= peak-_tie(peak)))[0]
    return tuple(map(int, labels))


def _score(block, panel, mass, context, origin, *, floor=-math.inf):
    """Use the same profile score for discovery, selection and contrary starts.

    A uniform stopping probability integrated over [0,1] gives
    P(K=k) = 1/(k(k+1)). At each K use the Dirichlet mode and charge the
    log density *relative to equal use*, not the density normalization
    on a simplex of different dimension. This is a regularized likelihood.
    """
    k = len(panel)
    fit = fit_frequency(block, panel, mass, separation=True)
    frequency = PSEUDOCOUNT * float(np.log(k * fit.frequency).sum())
    count, sequence = _priors(panel, context)
    odds = fit.bit_odds + prior_odds(panel, context)
    adjustment = _sequence_score(_row_mass(panel, context), odds) - sequence
    value = fit.log_likelihood + count + sequence + frequency + adjustment
    # A losing removal cannot enter the retained set. Erasure
    # checks affect its naming, never the intact removal ranking.
    if value < floor:
        return None
    # A new named row needs support against erasure wherever it differs
    # from another row. A singleton has no such comparison.
    separation, unsupported, disputed, labels = math.inf, (), None, ()
    if k > 1:
        gains, _, span = _loss_comparison(block, panel, fit.row_loss, fit)
        # A pair has one alternative explanation. Either member might be
        # affected, so integrate direction before judging additional rows.
        # A repair can remove only a row opposed on its own evidence.
        paired = np.logaddexp(gains, gains.T) - math.log(2.)
        separation = -float(paired.max())
        opposed = (paired > _ROUNDING) & (gains > _ROUNDING)
        if opposed.any():
            unsupported = _erasures(opposed, fit.frequency)
            labels = _projection(opposed, gains, unsupported)
            # Two damaged versions of one founder can each look like
            # the other partner. Their private alleles remain disputed
            # on a surviving word, including after a further contraction.
            mutual = opposed & opposed.T
            if mutual.any():
                disputed = _disputes(panel, mutual, span)
    return LocalCandidate(panel, fit.frequency, fit.log_likelihood, count, sequence,
                          frequency, -math.inf if unsupported else value, fit.converged, origin, separation=separation,
                          unsupported=unsupported, sequence_adjustment=adjustment, loss_ambiguous=disputed,
                          labels=labels)


def _distances(panel):
    """Pairwise Hamming distances, excluding the row itself."""
    distance = (panel[:, None] != panel).sum(axis=-1)
    np.fill_diagonal(distance, panel.shape[1] + 1)
    return distance


def _disputes(panel, plausible, span):
    different = panel[:, None] != panel
    mask = np.any(different & plausible[:, :, None], axis=1)
    for i, j in zip(*np.nonzero(plausible & (span >= math.log(WITHHOLD) - _ROUNDING))):
        sites = np.flatnonzero(different[i, j])
        mask[i, sites[0]:sites[-1]+1] = True
    return mask


def _loss_mask(block, panel, detail):
    """Would the call survive each possible loss explanation?

    For each competing sequence challenge *all* its differences together
    with equal prior odds of loss vs intact. Withhold a disputed bit if
    any donor reaches the release abstention cost. Extra rows therefore
    cannot dilute a viable alternative. At shared sites only the
    contiguous loss component contests the allele. The sum of
    fixed-panel conditional contrasts is a
    composite sensitivity diagnostic. It need not equal the likelihood
    of jointly erasing a physical tract along one shared copying path.
    """
    rows = detail.row_loss
    score, depth, span = _loss_comparison(block, panel, rows, detail)
    # Localize damage for abstention only. The same evidence cannot earn
    # a second reward in the competition between founder counts.
    interval = _intervals(rows, len(rows) + len(block.observed), depth,
                          block.loss_geometry, detail.weighted_loss, block.map_work)
    plausible = score >= math.log(WITHHOLD / (1 - WITHHOLD)) - _ROUNDING
    disputed = _disputes(panel, plausible, span)
    responsive = detail.peak_response > _ROUNDING
    return responsive & (disputed | (interval >= math.log(WITHHOLD) - _ROUNDING))


# Only numerical ties in nats, at the scale of the quantities compared.
_ROUNDING = math.sqrt(np.finfo(float).eps)


def _tie(value):
    return _ROUNDING + 64 * math.ulp(value)


def _shared_rows(gl, active):
    """Propose a,b,c from a+b and a+c even without a homozygous anchor.

    Compare sharing zero, one or two constant rows with a focal sample,
    treating unseen alleles here as independent fair draws. Find a
    second sample with the strongest evidence for one shared row. Pool
    same-pair observations and evidence for the two nonshared alleles.
    These are soft proposal weights. Overlapping comparisons are never
    multiplied into the panel objective or reported as relationships.
    Two focal scans give O(N L) work instead of all pairs.
    """
    half = np.logaddexp(gl[..., :2], gl[..., 1:]) - math.log(2)
    single = np.logaddexp(half[..., 0], half[..., 1]) - math.log(2)

    def sharing(i):
        independent = (single + single[i]).sum(axis=1)
        one = (logsumexp(half + half[i], axis=2) - math.log(2)).sum(axis=1)
        two = logsumexp(gl + gl[i] + np.log([.25, .5, .25]), axis=2).sum(axis=1)
        return np.stack((independent, one, two), axis=1)

    # Prefer a focal sample that constrains the most dosage evidence.
    information = (gl.max(axis=2) - single).sum(axis=1)
    i = np.argmax(np.where(active, information, -np.inf))
    left = sharing(i)
    gain = left[:, 1] - np.logaddexp(left[:, 0], left[:, 2])
    gain[~active] = gain[i] = -np.inf
    j = np.argmax(gain)
    left = softmax(left, axis=1)
    right = softmax(sharing(j), axis=1)
    # Sharing one row with only one of the two samples points to that
    # sample's nonshared row. Sum alternate assignments to the other copy.
    first = np.einsum("i,ijk->jk", left[:, 2], gl)
    second = np.einsum("i,ijk->jk", right[:, 2], gl)
    own = np.einsum("i,ijk->jk", left[:, 1] * right[:, 0], half)
    other = np.einsum("i,ijk->jk", right[:, 1] * left[:, 0], half)
    bits = np.array(list(product(range(2), repeat=3)), dtype=np.int8).T
    a, b, c = bits
    value = first[:, a+b] + second[:, a+c] + own[:, b] + other[:, c]
    return bits[:, value.argmax(axis=1)]


def _partner_scores(ref, alt, panel):
    """Constant-partner pilot used only to generate proposals.

    Log mass of the block given each possible partner j for one
    distinguished copy, using the two precomputed allele tables. This
    avoids materializing the N × K × L cube for each proposed seed.
    """
    return ref.sum(axis=1, keepdims=True) + (alt - ref) @ panel.T


def _pooled_change(panel, copies):
    """Propose a transmitted mosaic from coordinated posterior changes.

    For each sample match the largest decrease and increase in named
    copy count between endpoints. A stable companion cancels. Pool the
    strongest directed change, weighted by the amount that can move
    from the first row to the second. A site copies the donor whose
    support exceeds its endpoint midpoint. Only the subsequent full fit
    decides whether this effective row earns its place in the dictionary.
    It is not a claim about a new biological founder or a crossover.
    """
    k = len(panel)
    change = copies[:, 0, :k] - copies[:, -1, :k]
    first = np.argmax(change, axis=1)
    last = np.argmin(change, axis=1)
    amount = np.minimum(change.max(axis=1), -change.min(axis=1))
    amount = np.where(amount > _ROUNDING, amount, 0.)
    if not amount.any():
        return None, 0
    pair = k * first + last
    total = np.bincount(pair, weights=amount, minlength=k*k)
    tied = np.flatnonzero((total > 0) & (total >= total.max() - _tie(total.max())))
    a, b = divmod(tied[0], k)
    weight = np.where(pair == tied[0], amount, 0.)
    contrast = copies[..., a] - copies[..., b]
    pooled = weight @ (2*contrast - contrast[:, :1] - contrast[:, -1:])
    return np.where(pooled > _ROUNDING, panel[a], panel[b]), len(tied) - 1


_FLOOR = math.log(np.finfo(float).tiny)
_MAX_REFINE = 16
# Both soft residuals and joint edits stop on stable words. Limit
# the cost of these approximate nominations to six updates apiece.
_PROPOSAL_PASSES = 6


def _word_mass(panel, logits, offsets, *, flip=False):
    """Sum over one donor for the whole word, or for each single-bit edit.

    Changing a bit multiplies its donor's mass by that allele's odds.
    Shift by the best intact donor before either positive sum. Both
    probabilities are interior, so the multipliers are bounded. No
    panel × donors × sites array is needed.
    """
    joint = panel @ logits.T + offsets
    peak = joint.max(axis=1)
    with np.errstate(under="ignore"):
        weights = np.exp(joint - peak[:, None])
    if not flip:
        return peak + np.log(weights.sum(axis=1))
    odds = np.exp(logits)
    return peak[:, None] + np.log(np.where(panel, weights @ (1. / odds), weights @ odds))


class _CohortPrior:
    """One normalized word law for every row, including rare founders.

    Offspring need not represent the founders in equal proportions. Pool
    the cohort product C with the uninformative product U at word level.
    Equal weights minimize the worst log penalty for using this mixture
    instead of either component (at most log 2 per row). Neither component
    inspects the other proposed rows. Condition each product on any
    independent outside prediction F before mixing. Thus CF/sum(CF)
    and F still have equal weight even when they strongly disagree.
    """

    def __init__(self, block, context=None):
        bg = np.broadcast_to(block.background, block.log_gl.shape)
        active = block.observed.any(axis=1)
        # A completely unobserved block has no informative library.
        peers = bg[active] if active.any() else bg
        w = block.weights[active] if active.any() else block.weights
        p = np.average(peers[..., 2] + .5*peers[..., 1], weights=w, axis=0)
        eps = np.spacing(.5)
        p = np.clip(p, eps, 1.-eps)
        ref = np.log1p(-p)
        self.base_odds = np.log(p)-ref
        self.offset = ref.sum()
        self.uniform = -len(p)*math.log(2.)
        self.external = context if context is not None and context.covered else None
        if self.external is not None:
            self.offset -= self.external.log_overlap(p)
            self.uniform = 0.

    def _base(self, panel, *, flip=False):
        cohort = panel @ self.base_odds + self.offset
        if flip:
            cohort = cohort[:, None] + (1.-2.*panel)*self.base_odds
        return np.logaddexp(cohort, self.uniform) - math.log(2.)

    def log_mass(self, panel):
        mass = self._base(panel)
        if self.external is not None:
            mass += self.external.log_mass(panel)
        return mass

    def flip_log_mass(self, panel):
        mass = self._base(panel, flip=True)
        if self.external is not None:
            mass += self.external.flip_log_mass(panel)
        return mass


@njit(nogil=True, cache=True)
def _birth_cells(table):
    """Pack the observed cells in sample and site order once per search.

    Every seed and iteration uses the same emissions and log contrasts.
    Missing cells never enter either pass. Cumulative ends also represent
    samples with no informative markers.
    """
    n, width = table.shape[:2]
    count = np.count_nonzero(table[:, :, 8])
    ends = np.empty(n, np.int64)
    site = np.empty(count, np.int64)
    values = np.empty((count, 6))
    z = 0
    for i in range(n):
        for t in range(width):
            cell = table[i, t]
            if cell[8]:
                site[z] = t
                r, h, b = max(_FLOOR, cell[0]), max(_FLOOR, cell[1]), max(_FLOOR, cell[2])
                values[z, 0], values[z, 1], values[z, 2] = cell[9], cell[10], cell[11]
                values[z, 3], values[z, 4], values[z, 5] = h-r, b-h, b-r
                z += 1
        ends[i] = z
    return ends, site, values


@njit(nogil=True, cache=True)
def _soft_birth_em(cells, words, index, frequency, evidence, seed_q, site_prior_odds):
    """Score all partners sharing a column in one pass over observed sites.

    Each distinct pattern has two possible sums of log likelihoods,
    indexed by the partner allele. At the next step, all its sites
    share the same posterior mass on ALT partners. The candidate's
    own dosage term and the updated probabilities remain site specific.
    """
    ends, site, values = cells
    n, length = len(ends), len(index)
    u, k = words.shape
    pair = np.empty((u, 2))
    alt = np.empty(u)
    log_frequency = np.log(frequency)
    weight = np.empty(k)
    dosage = seed_q.copy()
    updated = np.empty(length)
    answer = np.full(length, -1, np.int8)
    prior = -math.log(2*n)
    rival = math.log(2*n-1)
    for iteration in range(_PROPOSAL_PASSES):
        floor = max(.002, .04 * .4**iteration)
        for t in range(length):
            dosage[t] = min(1. - floor, max(floor, dosage[t]))
        updated.fill(0.)
        gain = 0.
        start = 0
        for i in range(n):
            stop = ends[i]
            pair.fill(0.)
            self_score = prior
            for z in range(start, stop):
                t = site[z]
                g = index[t]
                b = dosage[t]
                a = 1. - b
                ref = a*values[z, 0] + b*values[z, 1]
                var = a*values[z, 1] + b*values[z, 2]
                pair[g, 0] += max(_FLOOR, math.log(ref))
                pair[g, 1] += max(_FLOOR, math.log(var))
                # Both homologues have the same uncertain founder bit.
                # That single draw permits 00 and 11 only.
                same = a*values[z, 0] + b*values[z, 2]
                self_score += math.log(max(same, np.finfo(np.float64).tiny))

            weight[:] = log_frequency
            for g in range(u):
                for j in range(k):
                    weight[j] += pair[g, words[g, j]]
            # One shifted sum gives the log evidence and every posterior
            # weight. Include the repeated draw, then normalize against
            # the rival in log space even if its support is much stronger.
            peak = max(self_score, weight.max())
            repeat = math.exp(self_score - peak)
            named = 0.
            for j in range(k):
                weight[j] = math.exp(weight[j] - peak)
                named += weight[j]
            aggregate = peak + math.log(repeat + named)
            gain += max(0., aggregate-evidence[i])
            scale = math.exp(peak - _add(aggregate, rival+evidence[i], False))
            twice = repeat*scale
            once = named*scale
            for g in range(u):
                mass = 0.
                for j in range(k):
                    mass += weight[j]*words[g, j]
                alt[g] = mass*scale
            for z in range(start, stop):
                t = site[z]
                mass = alt[index[t]]
                updated[t] += (once-mass)*values[z, 3] + mass*values[z, 4] + twice*values[z, 5]
            start = stop
        changed = False
        for t in range(length):
            odds = updated[t]
            bit = site_prior_odds[t] > _ROUNDING if abs(odds) <= _ROUNDING else odds > 0.
            changed |= bit != answer[t]
            answer[t] = bit
            dosage[t] = 1./(1.+math.exp(-min(40., max(-40., odds))))
        if not changed:
            break
    return answer, gain


@njit(cache=True, nogil=True)
def _children(word, single, double, odds, het, alt, both):
    """Split one label into two, with both sequences free to change.

    For one copy, odds is the ALT contrast averaged over its mate.
    For two copies, the three assignments have probabilities (1-p)^2,
    2p(1-p), p^2. Keep that joint event instead of counting the same
    heterozygote as two independent votes. Missing observations have
    zero contrast. This constant-pair fit only nominates a panel.
    """
    n, width = odds.shape
    log_two = math.log(2.)
    gain = np.zeros(width)
    field = np.zeros((3, width))
    copies = 0.
    for i in range(n):
        copies += single[i]+2.*double[i]
        for t in range(width):
            change = (1-2*word[t])*odds[i, t]
            once = _add(0., change, False) - log_two
            gain[t] += single[i]*once + double[i]*(both[i, t]-alt[i, t]*word[t])
            # The joint 11 vs 00 contrast is independent of how the
            # copies were divided between the two children.
            field[2, t] += single[i]*odds[i, t] + double[i]*alt[i, t]

    # Start by splitting equally on the strongest site. At an
    # indistinguishable pivot use canonical site order.
    peak = gain.max()
    pivot = 0
    while gain[pivot] < peak-_ROUNDING:
        pivot += 1
    left, right = word.copy(), word.copy()
    right[pivot] ^= 1
    share = .5
    terms = np.empty((n, 5))
    for step in range(_PROPOSAL_PASSES+1):
        # For fixed children the five complete sequence likelihoods do
        # not depend on their share. Normalize single and double carriers
        # separately. The largest term in each group then equals one.
        ll = 0.
        for i in range(n):
            x = y = xx = xy = yy = 0.
            for t in range(width):
                u, v = left[t]-word[t], right[t]-word[t]
                x += u*odds[i, t]
                y += v*odds[i, t]
                xx += u*alt[i, t]
                yy += v*alt[i, t]
                xy += het[i, t]-word[t]*alt[i, t] if u != v else u*alt[i, t]
            one, two = max(x, y), max(xx, xy, yy)
            ll += single[i]*one + double[i]*two
            terms[i, 0], terms[i, 1] = math.exp(x-one), math.exp(y-one)
            terms[i, 2] = math.exp(xx-two)
            terms[i, 3] = 2.*math.exp(xy-two)
            terms[i, 4] = math.exp(yy-two)

        # Even with stable words a change in share can expose the next
        # allele. Fit it before comparing the words or returning a rank.
        # As in the full fit, charge a half count per label.
        for _ in range(_STEPS):
            a, b = 1.-share, share
            count = PSEUDOCOUNT
            for i in range(n):
                x, y, xx, xy, yy = terms[i]
                count += single[i]*b*y/(a*x+b*y)
                count += double[i]*b*(a*xy+2.*b*yy)/(a*a*xx+a*b*xy+b*b*yy)
            updated = count/(copies+2.*PSEUDOCOUNT)
            difference = abs(updated-share)
            share = updated
            if difference <= _TOL:
                break

        a, b = 1.-share, share
        field[:2].fill(0.)
        for i in range(n):
            x, y, xx, xy, yy = terms[i]
            one, two = a*x+b*y, a*a*xx+a*b*xy+b*b*yy
            ll += single[i]*math.log(one) + double[i]*math.log(two)
            if step == _PROPOSAL_PASSES:
                continue
            wa, wb = single[i]*a*x/one, single[i]*b*y/one
            aa = double[i]*a*a*xx/two
            ab = double[i]*a*b*xy/two
            bb = double[i]*b*b*yy/two
            # Scores for 10, 01, 11 relative to 00 at each site.
            for t in range(width):
                cross = ab*het[i, t]
                field[0, t] += wa*odds[i, t]+aa*alt[i, t]+cross
                field[1, t] += wb*odds[i, t]+bb*alt[i, t]+cross
        if step == _PROPOSAL_PASSES:
            break
        changed = False
        for t in range(width):
            old = left[t]+2*right[t]
            best = 0
            score = 0.
            for j in range(3):
                if field[j, t] > score+_ROUNDING:
                    best, score = j+1, field[j, t]
            if score > (field[old-1, t] if old else 0.) + _ROUNDING:
                left[t], right[t] = best % 2, best // 2
                changed = True
        if not changed:
            break
    return left, right, ll


def _split_evidence(table):
    """Common floored contrasts for nomination, never for the full score."""
    gl = np.maximum(table[..., :7], _FLOOR)
    het = gl[..., 1]-gl[..., 0]
    alt = gl[..., 2]-gl[..., 0]
    log_two = math.log(2.)
    both = np.logaddexp(np.logaddexp(0., alt), log_two+het)-2.*log_two
    return gl, het, alt, both, alt-2.*het, gl[..., 4]-gl[..., 3]


def _independent(map_work, count, evaluate):
    """Score disjoint nominations on the same worker lanes as sample batches."""
    results = [None]*count

    def compute(i):
        results[i] = evaluate(i)

    for _ in map_work(compute, range(count)):
        pass
    return results


def _split_panels(evidence, candidate, mass, prior, omit, *, growth, map_work=map):
    """Separate the two descendants of each parent, ranked by expected improvement."""
    panel = candidate.panel
    k, width = panel.shape
    gl, het, alt, both, bend, unknown = evidence
    n = len(gl)
    single = np.empty((k, n))
    double = np.empty_like(single)
    odds = np.empty((k, n, width))
    ids = np.arange(k)
    for take, pair, _ in _responsibilities(gl, panel, candidate.frequency, mass):
        double[:, take] = pair[:, ids, ids].T
        pair[:, ids, ids] = 0.
        named = pair[:, :k, :k]
        total = named.sum(2)
        unseen = pair[:, :k, k]
        weight = total + unseen
        single[:, take] = 2.*weight.T
        # Normalize only conditional partner probabilities. A row with
        # no single-copy assignment receives no single-copy weight.
        term = total[..., None]*het[take, None, :] + (named @ panel)*bend[take, None, :]
        term += unseen[..., None]*unknown[take, None, :]
        np.divide(term, weight[..., None], out=term, where=weight[..., None] > 0.)
        odds[:, take] = term.swapaxes(0, 1)

    def split(i):
        return _children(panel[i], single[i], double[i], odds[i], het, alt, both)

    old = prior.log_mass(panel)
    ranked = []
    for i, (a, b, score) in enumerate(_independent(map_work, k, split)):
        if np.array_equal(a, b):
            continue
        children = np.stack((a, b))
        value = score + prior.log_mass(children).sum() - old[i]
        ranked.append((value, i, children))
    if not ranked:
        return
    # Keep the first two placements at either opportunity, including
    # non-identical runners-up. A full tie can cost K fits. Challenge
    # the whole tied set once at the fitted leader. Repeating that at
    # every count would be quartic.
    ranked.sort(key=lambda item: -item[0])
    slots = min(2, len(ranked))
    boundary = ranked[slots-1][0]
    margin = _tie(boundary)
    best = [x for x in ranked if x[0] > boundary+margin]
    tied = [x for x in ranked if abs(x[0]-boundary) <= margin]
    omit("lower split births", len(ranked)-len(best)-len(tied))
    if growth:
        tied.sort(key=lambda x: x[1])
        omit("tied split births", len(tied)+len(best)-slots)
        tied = tied[:slots-len(best)]
    for _, i, children in best + tied:
        yield np.vstack((np.delete(panel, i, axis=0), children))


@njit(cache=True, nogil=True)
def _flow(copies, flow, first, stop):
    """Sum opposite changes in copy mass once for each unordered pair.

    If x and y are changes at the same boundary, the two possible
    directions contribute max(-x*y, 0). Only differences for a single
    sample and one interval are needed at a time.
    """
    k = copies.shape[2]-1
    delta = np.empty(k)
    for s in range(len(copies)):
        for t in range(first, stop):
            for u in range(k):
                delta[u] = copies[s, t+1, u] - copies[s, t, u]
            for u in range(k-1):
                d = -delta[u]
                for v in range(u+1, k):
                    flow[t, u, v] += max(0., d * delta[v])


def _pair_flow(copies, map_work=map):
    n, length, size = copies.shape
    flow = np.zeros((length-1, size-1, size-1))

    def boundaries(first, stop):
        _flow(copies, flow, first, stop)

    _stripes(map_work, n, length-1, boundaries)
    return flow


@njit(cache=True, nogil=True)
def _swap_gains(panel, copies, carrier, odds, table, pairs):
    """Project only differing row pairs and reuse that plan across samples.

    One sample needs one running contrast per row pair. Cutting after
    a given difference changes |total| to |2*prefix-total|.
    """
    n, length, _ = copies.shape
    k = len(panel)
    m = len(pairs)
    # The same site and pair indices drive the forward and cut sums.
    offset = np.zeros(length + 1, np.int64)
    indices = np.empty((length*m, 2), np.int64)
    size = 0
    for t in range(length):
        for j in range(m):
            u, v = pairs[j]
            if panel[u, t] != panel[v, t]:
                indices[size, 0], indices[size, 1] = t, j
                size += 1
        offset[t+1] = size
    swap = np.zeros(size)
    cut = np.zeros(size)
    prefix = np.empty(size)
    total = np.empty(m)
    for s in range(n):
        total.fill(0.)
        for t in range(length):
            if offset[t] == offset[t+1]:
                continue
            mass = alt = 0.
            for j in range(k):
                mass += copies[s, t, j]
                alt += copies[s, t, j]*panel[j, t]
            ref = max(_FLOOR, table[s, t, 0])
            het = max(_FLOOR, table[s, t, 1])
            hom = max(_FLOOR, table[s, t, 2])
            for q in range(offset[t], offset[t+1]):
                j = indices[q, 1]
                u, v = pairs[j]
                side = panel[u, t]-panel[v, t]
                weight = 1.-min(carrier[s, t, u], carrier[s, t, v])
                swap[q] += side*weight*(odds[s, t, v]-odds[s, t, u])
                x, y = copies[s, t, u], copies[s, t, v]
                remaining = max(0., mass-x-y)
                a = max(0., alt-x*panel[u, t]-y*panel[v, t])
                p = min(1., (a+.5*max(0., 1.-remaining))/max(1., remaining))
                support = (x+y+copies[s, t, k])*weight
                total[j] += support*side*((1.-p)*(het-ref)+p*(hom-het))
                prefix[q] = total[j]
        for q in range(size):
            z = total[indices[q, 1]]
            cut[q] += abs(2.*prefix[q]-z)-abs(z)
    swapped = np.zeros((m, length))
    cuts = np.zeros_like(swapped)
    for q in range(size):
        t, j = indices[q]
        swapped[j, t] = swap[q]
        cuts[j, t] = cut[q]
    return swapped, cuts


def _phase_rewire_candidates(panel, detail, table, map_work):
    """Within-block two-row flow-cut, prefix-suffix crossover, and sitewise phase-swap moves."""
    k, length = panel.shape
    if k < 2 or length < 2:
        return []
    proposals = []
    seen = set()

    def add(cand, origin):
        key = cand.tobytes()
        if key not in seen:
            seen.add(key)
            proposals.append((cand, origin))

    # Positive flow means that one row gains mass as another loses it.
    flow = _pair_flow(detail.copies, map_work)
    sym = flow.sum(axis=0)
    pairs = []
    for u in range(k):
        for v in range(u + 1, k):
            if sym[u, v] > 0.75:
                diff = np.flatnonzero(panel[u] != panel[v])
                if len(diff) >= 2:
                    pairs.append((float(sym[u, v]), u, v, diff))
    pairs.sort(key=lambda x: (-x[0], panel[x[1]].tobytes(), panel[x[2]].tobytes()))
    for _, u, v, diff in pairs[:2]:
        gf = flow[:, u, v]
        int_flow = np.add.reduceat(gf, diff[:-1])
        if diff[-1] < length - 1:
            int_flow[-1] -= gf[diff[-1]:].sum()
        top_f = float(int_flow.max())
        if top_f <= 0.5:
            continue
        tied_m = np.flatnonzero(int_flow >= top_f - _tie(top_f))
        m_ends = (int(tied_m[0]), int(tied_m[-1])) if len(tied_m) > 1 else (int(tied_m[0]),)
        for m1 in m_ends:
            c1 = int(diff[m1 + 1])
            cand = panel.copy()
            cand[u, c1:], cand[v, c1:] = panel[v, c1:].copy(), panel[u, c1:].copy()
            add(cand, "phase cut")
        m1 = int(tied_m[0])
        if len(int_flow) >= 3:
            rem = int_flow.copy()
            rem[max(0, m1 - 1) : min(len(rem), m1 + 2)] = -1.0
            m2 = int(np.argmax(rem))
            if rem[m2] >= 0.35 * top_f and rem[m2] > 0.5:
                a, b = (m1, m2) if m1 < m2 else (m2, m1)
                ca, cb = int(diff[a + 1]), int(diff[b + 1])
                seg = panel.copy()
                seg[u, ca:cb], seg[v, ca:cb] = panel[v, ca:cb].copy(), panel[u, ca:cb].copy()
                add(seg, "phase segment")

    # Co-carriage determines eligibility. Rank every eligible pair by the
    # evidence for a phase change, including pairs with few carriers.
    carrier = detail.carrier[:, :, :k]
    co = carrier.reshape(-1, k).T @ carrier.reshape(-1, k)
    u, v = np.nonzero(np.triu(co > 0.5, 1))
    eligible = np.count_nonzero(panel[u] != panel[v], axis=1) >= 2
    if not eligible.any():
        return proposals
    pairs = np.column_stack((u[eligible], v[eligible]))
    # Price at most K pair groups, so the common O(K) dosage
    # reduction per group never adds a further order to the search.
    swap = np.empty((len(pairs), length))
    cuts = np.empty_like(swap)
    count = min(k, len(pairs))

    def compare(first, stop):
        region = slice(first*len(pairs)//count, stop*len(pairs)//count)
        swap[region], cuts[region] = _swap_gains(
            panel, detail.copies, carrier, detail.log_odds, table, pairs[region])

    _stripes(map_work, len(carrier), count, compare)

    def rank(bucket, gain, flip):
        # Sort tied edits exactly as the full panel bytes, storing only
        # one changed row. A decrease in an earlier row sorts first.
        # For the same edited row the second row changes oppositely.
        direction = 1 - 2 * int(panel[u, flip.argmax()])
        key = (direction, -direction*u, (panel[u] ^ flip).tobytes(), direction*v)
        bucket.append((-gain, key, u, v, flip))

    cross_scored, swap_scored = [], []
    for j, (u, v) in enumerate(pairs):
        diff = np.flatnonzero(panel[u] != panel[v])
        flip = swap[j] > _ROUNDING
        if 0 < flip.sum() < len(diff):
            rank(swap_scored, float(swap[j, flip].sum()), flip)

        gains = cuts[j, diff[:-1]]
        peak = float(gains.max())
        if peak > 2.0:
            tied = np.flatnonzero(gains >= peak - _tie(peak))
            for index in dict.fromkeys((tied[0], tied[-1])):
                flip = panel[u] != panel[v]
                flip[:diff[index+1]] = False
                rank(cross_scored, peak, flip)

    for scores, limit, origin in ((cross_scored, 2, "phase crossover"), (swap_scored, 3, "phase swap")):
        scores.sort(key=lambda item: item[:2])
        for _, _, u, v, flip in scores[:limit]:
            cand = panel.copy()
            cand[u, flip] ^= 1
            cand[v, flip] ^= 1
            add(cand, origin)
    return proposals


def _proposals(table, observed, cells, candidate, detail, site_prior_odds, omit, map_work):
    """Nominate residual rows from soft assignments, mosaics and disjoint pairs."""
    panel, frequency = candidate.panel, candidate.frequency
    length = table.shape[1]
    seen = np.asarray(observed, dtype=bool)
    active = seen.any(axis=1)
    evidence = detail.sample_log_likelihood - table[..., 7].sum(axis=1)
    existing = {row.tobytes() for row in panel}
    additions = []
    seen_add = set()

    def push(row):
        key = row.tobytes()
        if row.ndim == 1 and key in existing:
            return
        if key not in seen_add:
            seen_add.add(key)
            additions.append(row)

    # Soft-EM residual births from complementary unexplained focal signals.
    g = np.maximum(table[..., 3:5], _FLOOR)
    partner = _partner_scores(g[..., 0], g[..., 1], panel) + np.log(frequency)
    one_partner = logsumexp(partner, axis=1)
    partner_gain = np.where(active, one_partner - evidence, -np.inf)
    excess = np.where(active, -evidence, -np.inf)
    absent_sites = np.where(active, detail.copies[..., -1].sum(axis=1), -np.inf)

    best_pg = float(partner_gain.max())
    tied_pg = np.flatnonzero(partner_gain >= best_pg - _tie(best_pg)) if math.isfinite(best_pg) else np.empty(0, int)
    skipped_samples = max(0, len(tied_pg) - 1)
    omitted_partners = 0

    focals = []
    for score_vec, min_val in ((excess, -math.inf), (absent_sites, 0.5), (partner_gain, -math.inf)):
        best = float(score_vec.max())
        if not math.isfinite(best) or best <= min_val:
            continue
        s = int(np.flatnonzero(score_vec >= best - _tie(best))[0])
        if s not in focals:
            focals.append(s)

    e0, e1, e2 = table[..., 9], table[..., 10], table[..., 11]
    # Use the observed patterns only. Storage is at most the size of
    # the panel, even if every column has a different partner pattern.
    words, index = np.unique(panel.T, axis=0, return_inverse=True)
    words = np.ascontiguousarray(words)
    index = np.ascontiguousarray(index.reshape(-1), dtype=np.int64)
    seeds = []
    for s in focals:
        ranked = np.argsort(-partner[s], kind="stable")
        top_p = float(partner[s, ranked[0]])
        tied = ranked[partner[s, ranked] >= top_p - _tie(top_p)]
        omitted_partners += max(0, len(tied) - 2)
        odds = np.diff(np.maximum(table[s, :, :3], _FLOOR), axis=1)
        for j in tied[:2]:
            q_sub = expit(np.clip(odds[np.arange(length), panel[j]], -40.0, 40.0))
            seeds.append(q_sub)
        seeds.append((0.5*e1[s] + e2[s]) / np.maximum(e0[s] + e1[s] + e2[s], 1.0e-300))

    def birth(i):
        return _soft_birth_em(cells, words, index, frequency, evidence, seeds[i], site_prior_odds)

    soft_scored = []
    for row, gain in _independent(map_work, len(seeds), birth):
        key = row.tobytes()
        if key not in existing:
            soft_scored.append((gain, key, row))

    soft_scored.sort(key=lambda x: (-x[0], x[1]))
    if soft_scored:
        top_g = soft_scored[0][0]
        kept = 0
        for g_est, key, row in soft_scored:
            if kept < 2 or g_est >= top_g - _tie(top_g):
                if key not in seen_add:
                    push(row)
                    kept += 1
            else:
                break

    # Transmitted mosaic proposal from coordinated posterior switches.
    mosaic, omitted_mc = _pooled_change(panel, detail.copies)
    if mosaic is not None:
        push(mosaic)

    # Disjoint unexplained pair: require both copies absent to beat any single partner.
    bg_pair = table[..., 6].sum(axis=1)
    pair_gain = np.where(active, bg_pair - evidence, -np.inf)
    elig = (pair_gain > _ROUNDING) & (bg_pair >= one_partner - _ROUNDING)
    skipped_pairs = 0
    if elig.any():
        pair_excess = np.where(elig, -evidence, -np.inf)
        best_ex = float(pair_excess.max())
        peers = np.flatnonzero(pair_excess >= best_ex - _tie(best_ex))
        skipped_pairs = len(peers) - 1
        dose = table[peers[0], :, :3].argmax(axis=1)
        if np.any(dose == 1):
            push(np.stack((dose // 2, (dose + 1) // 2)).astype(np.int8))

    omit("tied residual samples", skipped_samples)
    omit("tied residual partners", omitted_partners)
    omit("tied residual pairs", skipped_pairs)
    omit("tied endpoint changes", omitted_mc)
    return additions


@njit(cache=True, nogil=True)
def _mate_terms(gl, panel, lp):
    """Accumulate REF offsets and ALT increments together, without N×L temporaries."""
    n, (k, width) = len(gl), panel.shape
    delta = np.empty((n, k+1, width))
    offset = np.empty((n, k+1))
    for i in range(n):
        for j in range(k+1):
            total = 0.
            for t in range(width):
                first = panel[j, t] if j < k else 3
                ref = gl[i, t, first]
                delta[i, j, t] = gl[i, t, first+1] - ref
                total += ref
            offset[i, j] = total + lp[j]
    return delta, offset


def _constant_pairs(gl, panel, lp, delta, offset):
    """Joint log weights of constant donor pairs, including one unseen label."""
    k = len(panel)
    joint = np.empty((len(gl), k+1, k+1))
    joint[:, :, :k] = delta @ panel.T + offset[:, :, None] + lp[:k]
    joint[:, :k, k] = joint[:, k, :k]
    joint[:, k, k] = gl[:, :, 6].sum(1) + 2*lp[k]
    return joint


def _log_pairs(gl, panel, frequency, mass):
    """Normalized ordered log weights and evidence in bounded sample batches."""
    with np.errstate(divide="ignore"):
        lp = np.log(np.r_[(1.-mass)*frequency, mass])
    delta, offset = _mate_terms(gl, panel, lp)
    width = panel.shape[1]
    for start in range(0, len(gl), width):
        take = slice(start, start+width)
        joint = _constant_pairs(gl[take], panel, lp, delta[take], offset[take])
        peak = joint.max(axis=(1, 2))
        joint -= peak[:, None, None]
        normalizer = np.log(np.exp(joint).sum(axis=(1, 2)))
        joint -= normalizer[:, None, None]
        yield take, joint, peak + normalizer


def _responsibilities(gl, panel, frequency, mass):
    for take, joint, log_fit in _log_pairs(gl, panel, frequency, mass):
        np.exp(joint, out=joint)
        yield take, joint, log_fit


def _shared_residuals(table, leader, odds, evidence, omit):
    """Pool samples with evidence of a common missing row.

    Integrate the unassigned bit against the cohort frequency and the
    other homologue against the fitted dictionary. For a focal sample,
    repeat with its posterior bit probabilities in place of the prior.
    This predicts *other* samples under shared vs independent residuals.
    The conditional mate can differ across samples. Marginals across
    sites are a proposal approximation only, never likelihood factors
    in the panel score.
    """
    panel = leader.panel
    n = len(table)
    k = len(panel)
    gl = np.maximum(table[..., :3], _FLOOR)
    x, y, z = np.moveaxis(np.exp(gl), 2, 0)
    first, second = gl[..., 1]-gl[..., 0], gl[..., 2]-gl[..., 1]
    log_f = np.log(leader.frequency)

    def partners(p):
        ref = np.log((1.-p)*x + p*y)
        alt = np.log((1.-p)*y + p*z)
        return _partner_scores(ref, alt, panel) + log_f

    scores = partners(expit(odds))
    marginal = logsumexp(scores, axis=1)
    gain = marginal - (evidence - table[..., 7].sum(1))
    # At most one focal sample per named row in the work budget.
    # Break nomination ties in canonical sample order.
    limit = min(k, n)
    cut = np.partition(gain, n-limit)[n-limit]
    tolerance = _tie(cut)
    certain = np.flatnonzero(gain > cut+tolerance)
    tied = np.flatnonzero(np.abs(gain-cut) <= tolerance)
    omit("tied residual carriers", len(certain)+len(tied)-limit)
    anchors = np.r_[certain, tied[:limit-len(certain)]]
    mate = softmax(scores[anchors], axis=1) @ panel
    posterior = ((1.-mate)*expit(odds + first[anchors]) + mate*expit(odds + second[anchors]))
    # One more sampled copy in 2N. Never count the focal sample again.
    rival = math.log(2*n-1)
    contrast = second-first
    rows = set()
    for i, own, p in zip(anchors, mate, posterior, strict=True):
        joint = partners(p)
        share = expit(logsumexp(joint, axis=1) - marginal - rival)
        share[i] = 0.
        partner = softmax(joint, axis=1) @ panel
        delta = first[i] + own*contrast[i] + share @ (first + partner*contrast)
        rows.add((delta + odds > _ROUNDING).astype(np.int8).tobytes())
    return rows.difference(row.tobytes() for row in panel)


@njit(cache=True, nogil=True)
def _pair_edits(panel, field, interaction):
    """At each marker choose the best positive single or joint change.

    In the quadratic expectation a repeated label contributes its
    diagonal once. Two different labels contribute in both orders.
    """
    k, length = panel.shape
    gains = np.empty(k)
    changed = False
    for t in range(length):
        for i in range(k):
            slope = field[i, t] + interaction[i, i, t]
            for j in range(k):
                if i != j and panel[j, t]:
                    slope += 2.*interaction[i, j, t]
            gains[i] = (1 - 2*panel[i, t])*slope
        best, a, b = 0., -1, -1
        for i in range(k):
            if gains[i] > best + _ROUNDING:
                best, a, b = gains[i], i, i
            for j in range(i+1, k):
                sign = 1 if panel[i, t] == panel[j, t] else -1
                gain = gains[i] + gains[j] + 2*sign*interaction[i, j, t]
                if gain > best + _ROUNDING:
                    best, a, b = gain, i, j
        if a >= 0:
            panel[a, t] ^= 1
            if a != b:
                panel[b, t] ^= 1
            changed = True
    return changed


def _paired_word(evidence, leader, mass, prior):
    """Propose a panel under constant latent pairs, averaged over diplotypes.

    For binary u,v the log evidence is g0 + (g1-g0)(u+v)
    + (g2-2g1+g0)uv. Average its coefficients under the current
    responsibilities, including the unnamed mate. Change up to two
    bits jointly at each site. The true fit reinstates map and read
    transitions before this panel can compete.
    """
    panel = leader.panel.copy()
    k, width = panel.shape
    gl, first, _, _, bend, unknown = evidence
    frequency = leader.frequency
    for _ in range(_PROPOSAL_PASSES):
        field = np.ascontiguousarray(prior_odds(panel, prior))
        interaction = np.zeros((k, k, width))
        copies = np.full(k, PSEUDOCOUNT)
        for take, pair, _ in _responsibilities(gl, panel, frequency, mass):
            named = pair[:, :k, :k]
            field += 2*(named.sum(2).T @ first[take] + pair[:, :k, k].T @ unknown[take])
            interaction += (named.reshape(len(pair), k*k).T @ bend[take]).reshape(k, k, width)
            copies += 2*pair[:, :k].sum((0, 2))
        if not _pair_edits(panel, field, interaction):
            break
        frequency = copies/copies.sum()
    return panel


def _replacements(gl, leader, mass, bank, prior, omit):
    """Nominate a previously observed row in the best fully profiled panel.

    For this ranking only, integrate a constant copying pair at its
    fitted frequencies. Exclude the replaced slot from both partners.
    Include an absent partner and the event of drawing the new row
    twice. The row code changes by its exact amount. The count and
    frequency terms cancel. The full fit restores the map and refits
    the frequencies, also testing addition without displacement.
    """
    panel = leader.panel
    k, width = panel.shape
    keys = sorted(bank.difference(row.tobytes() for row in panel))
    if not keys:
        return ()
    rows = np.frombuffer(b"".join(keys), dtype=np.int8).reshape(-1, width)
    with np.errstate(divide="ignore"):
        lp = np.log(np.r_[(1.-mass)*leader.frequency, mass])
    n = len(gl)
    delta, offset = _mate_terms(gl, panel, lp)

    def pairs(words):
        return (delta.reshape(-1, width) @ words.T).reshape(n, k+1, -1) + offset[..., None]

    # O(N K²) work for exclusions. Slice very short blocks on the
    # sample axis too, bounding the temporary joint by O(width K²).
    intact = np.empty((k, n))
    for start in range(0, n, width):
        s = slice(start, start+width)
        joint = _constant_pairs(gl[s], panel, lp, delta[s], offset[s])
        intact[:, s] = _without_each(joint)[:, :k].T

    # Batch the row bank. At most O(K²) rows survive the search, so
    # retain only O(K) of their likelihoods for each reference partner.
    # A fully symmetric screen can have O(K³) co-leaders. Allow two
    # directions per displaced row across the entire tied band. Report any additional, untested nominees.
    best, winners, tied = -math.inf, [], 0
    old = prior.log_mass(panel)
    step = min(4*k, width)
    for start in range(0, len(rows), step):
        candidates = rows[start:start+step]
        price = prior.log_mass(candidates)
        values = pairs(candidates)
        suffix = np.logaddexp.accumulate(values[:, ::-1], axis=1)[:, ::-1]
        twice = _partner_scores(gl[..., 0], gl[..., 2], candidates)
        prefix = np.full_like(twice, -np.inf)
        for i in range(k):
            other = np.logaddexp(prefix, suffix[:, i+1])
            single = math.log(2.) + lp[i] + other
            changed = np.logaddexp(single, 2*lp[i] + twice)
            score = np.logaddexp(changed, intact[i, :, None]).sum(0)
            score += price - old[i]
            top = float(score.max())
            if top > best + _tie(top):
                winners.clear()
                tied = 0
            best = max(top, best)
            if top >= best - _tie(best):
                indices = np.flatnonzero(score >= best - _tie(best))
                tied += len(indices)
                for j in indices[:2*k-len(winners)]:
                    winners.append((i, candidates[j]))
            np.logaddexp(prefix, values[:, i], out=prefix)
        del values, suffix
    omit("tied replacements", tied - len(winners))
    return winners


@njit(inline="always")
def _contact_root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit
def _contact_tree(contact, difference, sites):
    """Join markers by pooled co-observation, without a dense marker graph.

    Each library links successive informative differences. Keep
    the two carrier directions apart. The inverse sum of their
    reciprocal supports gives a link strength limited by the less
    represented direction. These weights order proposals only.
    """
    m, n = len(sites), len(difference)
    contrast = np.abs(difference)
    # One edge per distinct consecutive pair, plus a zero-weight
    # spanning path so disconnected components are also tested.
    capacity = min(n*(m-1), m*(m-1)//2) + m-1
    source = np.empty(capacity, np.int64)
    target = np.empty(capacity, np.int64)
    strength = np.zeros(capacity)
    opposite = np.zeros(capacity)
    last = np.full(n, -1, np.int64)
    edge = np.full(m, -1, np.int64)
    count = 0
    for t in range(m):
        for r in range(n):
            value = contact[sites[t], r]
            if value <= 0. or contrast[r] <= _ROUNDING:
                continue
            p = last[r]
            last[r] = t
            if p < 0:
                continue
            e = edge[p]
            if e < 0 or target[e] != t:
                e = count
                count += 1
                source[e], target[e] = p, t
                edge[p] = e
            weaker = min(value, contact[sites[p], r])
            support = strength if difference[r] > 0. else opposite
            support[e] += contrast[r] * weaker
    for e in range(count):
        a, b = strength[e], opposite[e]
        strength[e] = a*b/(a+b)
        opposite[e] = a+b
    for t in range(1, m):
        source[count], target[count] = t-1, t
        count += 1

    # Kruskal's maximum spanning tree. Break ties by total support
    # so a one-sided contact outranks an artificial zero link.
    # Record parents after both children for the single-pass sums.
    parent = np.arange(m)
    size = np.ones(m, np.int64)
    node = np.arange(m)
    children = np.empty((m-1, 2), np.int64)
    used = 0
    ranking = np.argsort(-opposite[:count], kind="mergesort")
    for e in ranking[np.argsort(-strength[ranking], kind="mergesort")]:
        a = _contact_root(parent, source[e])
        b = _contact_root(parent, target[e])
        if a == b:
            continue
        children[used, 0], children[used, 1] = node[a], node[b]
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]
        node[a] = m+used
        used += 1
        if used == m-1:
            break
    return children


def _phase_weights(gl, modes, groups, mass, frequency):
    """Fold only the first slot. The partner keeps its complete sequence.

    Keep the fitted frequencies, including the relative shares of
    forms within a label. For each exchange pool the two disputed
    labels' total share and split it evenly. Apply the change to the
    log masses without re-evaluating any emission.
    """
    f = np.bincount(groups, weights=frequency)
    k = len(f)
    correction = np.log((f[:, None] + f) / (2.*f[:, None]))
    weights = np.full((len(gl), k+1, len(groups)+1), -np.inf)
    carriers = np.empty((len(gl), k))
    same = np.r_[groups, -1][:, None] == np.arange(k)
    for take, pair, _ in _log_pairs(gl, modes, frequency, mass):
        folded = weights[take]
        folded[:, k] = pair[:, -1]
        for column, label in enumerate(groups):
            np.logaddexp(folded[:, label], pair[:, column], out=folded[:, label])
        named = np.exp(folded[:, :k])
        # Expected count minus both-copy events is P(at least one).
        carriers[take] = 2*named.sum(2) - np.einsum("nkm,mk->nk", named, same)
    return weights, carriers, correction


@njit(cache=True, nogil=True)
def _phase_tables(gl, weights, precision):
    """Leave-two-out log sums with the two largest terms isolated.

    Each query discards a prefix of the two largest until the
    largest remaining weight is kept. Subtraction then retains at
    least a third of the sum. Even a tiny remainder after removing
    both dominant labels is represented directly.
    """
    n, k, m = weights.shape
    stats = np.empty((n, m, 5))
    for r in range(n):
        for z in range(m):
            a = b = rest = -np.inf
            for h in range(k):
                x = weights[r, h, z]
                a, x = max(a, x), min(a, x)
                b, x = max(b, x), min(b, x)
                rest = _add(rest, x, False)
            tail = _add(b, rest, False)
            stats[r, z, 0] = a
            stats[r, z, 1] = b
            stats[r, z, 2] = _add(a, tail, False)
            stats[r, z, 3] = tail
            stats[r, z, 4] = rest
    # Only grouping uses the stronger possible single-substitution
    # contrast. Its transform is monotone, so take the weaker of the
    # two transformed endpoints later, without repeating expm1.
    contact = np.zeros((gl.shape[1], n))
    for r in range(n):
        for t in range(gl.shape[1]):
            a, h, b = gl[r, t, 0], gl[r, t, 1], gl[r, t, 2]
            contrast = max(abs(a-h), abs(b-h))
            if contrast > _ROUNDING:
                contact[t, r] = -precision[r]*math.expm1(-contrast)
    return stats, contact


@njit(inline="always")
def _except_two(stats, n, z, x, y):
    # The maxima are copied directly from the weights, including ties.
    a, b = max(x, y), min(x, y)
    if a >= stats[n, z, 0]:
        if b >= stats[n, z, 1]:
            return stats[n, z, 4]
        total = stats[n, z, 3]
        return total + math.log1p(-math.exp(b-total))
    total = stats[n, z, 2]
    return total + math.log1p(-(math.exp(a-total)+math.exp(b-total)))


@njit
def _exchange_terms(step, tree, mass, positive, negative, value, terms, first, copies):
    """Both orders share one partner for the entire exchange.

    x and y are log odds of j over i on the two parts. The likelihood
    ratio of the exchange is (exp(x)+exp(y))/(1+exp(x+y)). The last
    entry holds the unchanged orientation for the same update.
    Also accumulate the log mass of copies on i alone, counting
    i+i twice. Pairs containing both names are handled separately.
    """
    total = positive - negative
    forward = mass - _add(0., total, False)
    backward = mass - _add(0., -total, False)
    m = len(tree)+1
    # Only non-root pieces give exchanges. Reuse the root slot
    # and the remaining tail for physical cuts and the reference.
    prefix = 0.
    for p in range(m-2):
        step[m+p] = step[tree[p, 0]] + step[tree[p, 1]]
    for p in range(m-1):
        prefix += step[p]
        step[2*m-2+p] = prefix
    step[-1] = 0.
    for p in range(len(value)):
        a = forward + step[p]
        terms[p] = _add(a, backward-step[p], False)
        value[p] = _add(value[p], terms[p], False)
        first[p] = _add(first[p], a + copies, False)


@njit
def _phase_gain(score, expected, frequency):
    """One EM lower bound for each orientation, including the reference."""
    for p in range(len(score)):
        count = gain = 0.
        for z in range(len(frequency)):
            if frequency[z] > 0.:
                c = expected[z, p]
                count += c
                gain += c*math.log(c/frequency[z])
        score[p] += max(0., gain - count*math.log(count))


@njit
def _phase_support(i, j, sites, children, panel, gl, modes, groups, weights,
                   margins, correction, frequency, precision):
    """Joint constant-pair nominations on the eligible differences only.

    Give the focal labels equal starting mass. Update their
    occupancies separately, holding the form shares inside each
    label fixed. Every external form is a separate partner.
    Marginalize the same partner over each whole partition.
    """
    m, count = len(sites), len(modes)
    size = 3*m-2
    score = np.zeros(size)
    expected = np.zeros((count+2, size))
    initial = np.zeros(count+2)
    for z in range(count):
        slot = count if groups[z] == i else count+1 if groups[z] == j else z
        initial[slot] += frequency[z]
        expected[slot] += PSEUDOCOUNT
    mean = (initial[count]+initial[count+1])*.5
    initial[count] = initial[count+1] = mean
    first = np.empty(size)
    value = np.empty(size)
    terms = np.empty((count+2, size))
    outside = np.empty(count+1)
    step = np.empty(size)
    small = _LOG_EPS - math.log(count+2)
    flat = np.zeros(count+2)
    live = np.zeros(count+2, np.bool_)
    scale = np.empty(size)
    for n in range(len(gl)):
        # Apply the measurement weight to each log marginal and
        # expected count, after summing both copies of that library.
        w = precision[n]
        if w <= 0.:
            continue
        # Unaffected pairs contain neither name or one of each.
        # Keep the mass per partner for the expected copy counts.
        neither = both = double = -np.inf
        for z in range(count+1):
            label = groups[z] if z < count else -1
            if label == i or label == j:
                term = weights[n, label, z] + 2.*correction[label, i+j-label]
                double = _add(double, term, False)
                if label == j:
                    term = weights[n, i, z] + _LOG_TWO + correction[i, j] + correction[j, i]
                    both = _add(both, term, False)
            else:
                outside[z] = _except_two(margins, n, z, weights[n, i, z], weights[n, j, z])
                neither = _add(neither, outside[z], False)
        base = _add(neither, both, False)
        live.fill(False)
        active = False
        for z in range(count+2):
            if z < count and (groups[z] == i or groups[z] == j):
                continue
            # An external mode, an unassigned copy, or two copies
            # of the same disputed label. Both copy orders count.
            if z == count+1:
                mass = double
            else:
                mass = _LOG_TWO + _add(weights[n, i, z] + correction[i, j],
                                       weights[n, j, z] + correction[j, i], False)
            positive = negative = 0.
            for p, t in enumerate(sites):
                bit = panel[i, t]
                if z == count+1:
                    d = gl[n, t, 2-2*bit] - gl[n, t, 2*bit]
                else:
                    mate = modes[z, t] if z < count else 3
                    d = gl[n, t, mate+1-bit] - gl[n, t, mate+bit]
                positive += max(0., d)
                negative += max(0., -d)
                step[p] = d
            # Even separating the two signs cannot gain more than
            # min(positive, negative) over the two orientations.
            if mass + min(positive, negative) >= base + small:
                if not active:
                    value.fill(base)
                    first.fill(-np.inf)
                    active = True
                live[z] = True
                copies = _LOG_TWO if z == count+1 else 0.
                _exchange_terms(step, children, mass, positive, negative, value, terms[z], first, copies)

        # Constant contributions cancel from the contrast. They
        # share one expected copy sum across all partitions.
        if not active:
            flat[count] += w*math.exp(both-base)
            flat[count+1] -= w*math.expm1(neither-base)
            for z in range(count):
                if groups[z] != i and groups[z] != j and outside[z]+_LOG_TWO >= base+small:
                    flat[z] += 2.*w*math.exp(outside[z]-base)
            continue
        for p in range(size):
            log_z = value[p]
            scale[p] = w*math.exp(base-log_z)
            score[p] += w*log_z
            # A mixed i+j pair contributes once to each label. The
            # remaining pairs touching either label have one copy
            # each, except for i+i and j+j which have two.
            shared = math.exp(both-log_z)
            touched = -math.expm1(neither-log_z)
            if live[count+1]:
                touched += math.exp(terms[count+1, p]-log_z)
            own = math.exp(first[p]-log_z)
            expected[count, p] += w*(shared + own)
            expected[count+1, p] += w*max(0., touched - own)
        for z in range(count):
            if groups[z] == i or groups[z] == j:
                continue
            if outside[z]+_LOG_TWO < base+small and not live[z]:
                continue
            fixed = 2.*math.exp(outside[z]-base) if math.isfinite(base) else 0.
            for p in range(size):
                expected[z, p] += fixed * scale[p]
            if live[z]:
                for p in range(size):
                    expected[z, p] += w*math.exp(terms[z, p]-value[p])
    for z in range(count+2):
        for p in range(size):
            expected[z, p] += flat[z]
    _phase_gain(score, expected, initial)
    for p in range(size-1):
        score[p] = score[-1] - score[p]
    return score[:2*m-2], score[2*m-2:-1]


def phase_workspace(samples, width, modes):
    """Private bytes per simultaneous pair, beyond the shared output.

    Two indices, two strengths and stable sorting work per edge.
    Per-site vectors cover the merge tree and the two expected-copy
    tables. Neither the contact transform nor weights are replicated.
    """
    edges = min(samples*(width-1), width*(width-1)//2) + width-1
    return 96*edges + 40*samples + 64*modes + 64*(modes+8)*width + (64 << 10)


@njit(cache=True, nogil=True)
def _phase_pair(i, j, panel, gl, modes, groups, weights, carriers, dispute, correction, frequency,
                precision, outside, contact, output):
    """A single pair owns every cut and tree index in its output slice."""
    labels, counts, cuts, parents = output
    sites = np.flatnonzero((panel[i] != panel[j]) & ~(dispute[i] | dispute[j]))
    m = len(sites)
    if m < 2:
        return
    threshold = math.log((1.-WITHHOLD)/WITHHOLD) - _ROUNDING
    children = _contact_tree(contact, carriers[:, i] - carriers[:, j], sites)
    support, physical = _phase_support(
        i, j, sites, children, panel, gl, modes, groups, weights, outside, correction, frequency, precision)
    for p in range(m-1):
        cuts[i, j, sites[p]] = physical[p] < threshold

    # A site's deepest weak ancestor identifies its piece.
    # Also retain the containing cuts. Swapping a union is
    # different from swapping each of its pieces separately.
    label = np.ones(2*m-1, np.int32)
    count = 1
    for p in range(m-2, -1, -1):
        for side in range(2):
            child = children[p, side]
            # The two children of the root are complements.
            if support[child] < threshold and (p < m-2 or side == 0):
                count += 1
                parents[i, j, count] = label[m+p]
                label[child] = count
            else:
                label[child] = label[m+p]
    for p in range(m):
        labels[i, j, sites[p]] = label[p]
    counts[i, j] = count


def _phase_parts(panel, gl, modes, groups, weights, carriers, dispute, correction, frequency, precision, map_work):
    """Compare all named pairs on the grant already used for sample sweeps."""
    k, width = panel.shape
    outside, contact = _phase_tables(gl, weights, precision)
    output = (np.zeros((k, k, width), np.int32), np.zeros((k, k), np.int32),
              np.zeros((k, k, width), np.bool_), np.zeros((k, k, 2*width), np.int32))
    pairs = list(combinations(range(k), 2))

    def compare(p):
        i, j = pairs[p]
        _phase_pair(i, j, panel, gl, modes, groups, weights, carriers, dispute, correction,
                    frequency, precision, outside, contact, output)

    compare.scratch = phase_workspace(len(gl), width, len(modes))
    for _ in map_work(compare, range(len(pairs))):
        pass
    return output


def _unlinked(piece, boundary):
    """Sites outside the common anchor of the unresolved partitions.

    Cutting at all weak boundaries and intersecting with the marker
    components gives their common refinement. A strict majority in
    one part is an anchor under every individual challenge. A tied
    split or several small parts supply no such assignment.
    """
    sites = np.flatnonzero(piece)
    section = np.cumsum(boundary[sites]) - boundary[sites]
    cell = piece[sites]*(len(sites)+1) + section
    _, ids, counts = np.unique(cell, return_inverse=True, return_counts=True)
    uncertain = np.ones(len(piece), bool)
    uncertain[sites] = 2*counts[ids] <= len(sites)
    return uncertain


def _phase_challenges(block, modes, panel, groups, dispute, mass, gl):
    """Challenge connections between named founders, including all their modes.

    Ordered pair probabilities group both orientations that share
    a partner. One comparison spans all markers. Only the full
    refit with the working map judges a proposed exchange.
    """
    k, width = panel.shape
    if k < 2 or width < 2:
        return
    weights, carriers, correction = _phase_weights(gl, modes.panel, groups, mass, modes.frequency)
    labels, counts, cuts, parents = _phase_parts(
        panel, gl, modes.panel, groups, weights, carriers, dispute, correction, modes.frequency,
        block.weights, block.map_work)
    del weights
    # Test each unordered partition once. A whole block with no
    # distinguishing anchors must not silently certify its own phase.
    left = len(modes.panel)
    for i, j in zip(*np.nonzero((counts > 1) | cuts.any(axis=2))):
        piece = labels[i, j]
        veto = _unlinked(piece, cuts[i, j])
        sites = piece != 0
        first = int(sites.argmax())
        edges = np.flatnonzero(cuts[i, j])
        count = counts[i, j]
        if len(edges) > left or count > left + 1:
            yield i, j, None, veto
            continue
        # The first site defines the unflipped side. A weak tree
        # edge and a physical cut can describe the same exchange.
        index = np.arange(width)
        seen = {(sites & (index > a)).tobytes() for a in edges}
        work = piece.copy()
        for a in range(count, 1, -1):
            flip = work == a
            work[flip] = parents[i, j, a]
            if flip[first]:
                flip ^= sites
            seen.add(flip.tobytes())
        if len(seen) > left:
            yield i, j, None, veto
            continue
        left -= len(seen)
        unclear = dispute[i] | dispute[j]
        contrast = block.weights * np.abs(carriers[:, i] - carriers[:, j])
        for mask in sorted(seen):
            change = np.frombuffer(mask, bool)
            other = sites & ~change
            # A disputed site can travel with one end. It cannot be
            # the evidence connecting the ends. Allocate it using
            # libraries reaching just one side, weighted by their
            # carrier contrast. The full likelihood tests the result.
            if unclear.any():
                left_reads = block.observed[:, change].any(axis=1)
                right_reads = block.observed[:, other].any(axis=1)
                votes = contrast * (left_reads.astype(float) - right_reads)
                side = np.einsum("i,ij->j", votes, block.observed[:, unclear])
                change = change.copy()
                change[unclear] = side > _ROUNDING
                other[unclear] = side < -_ROUNDING
            yield i, j, change, veto
            if len(groups) != k or unclear.any():
                # Different numbers of apparent forms on the two
                # sides break the usual complement symmetry.
                yield i, j, other, veto


def _exchange(panel, groups, i, j, flip, length):
    """Exchange observed pieces without complementing a partner's allele.

    The crossed set contains every distinct combination of an end from
    one group and the opposite end from the other. A rearrangement can
    simplify the panel. If the exchange needs more modes than were
    observed, it is an untested expansion. Do not certify the join.
    """
    side = (groups == i) | (groups == j)
    left, right = panel[groups == i], panel[groups == j]

    def pieces(rows, take):
        return np.unique(rows[:, take], axis=0)

    blocks = [(pieces(a, ~flip), pieces(b, flip)) for a, b in ((left, right), (right, left))]
    count = sum(len(a)*len(b) for a, b in blocks)
    if count > int(side.sum()):
        return None
    trial = np.empty((count, length), np.int8)
    p = 0
    for a, b in blocks:
        q = p + len(a)*len(b)
        trial[p:q, ~flip] = np.repeat(a, len(b), axis=0)
        trial[p:q, flip] = np.tile(b, (len(a), 1))
        p = q
    return _canonical(np.vstack((panel[~side], trial)), length)


def _affected(first, second, flip):
    """An orientation can be reversed as a whole. Address only the shorter side of an exchange."""
    distinct = first != second
    one = flip & distinct
    other = ~flip & distinct
    side = int(one.sum()) - int(other.sum())
    if not side:
        return distinct
    return one if side < 0 else other


def _fitted_swaps(panel, fitted, paths):
    """Recognize an already fitted exchange from either of its two orders.

    After cancelling identical rows, two removed and two added words
    with the same sitewise dosage define a phase swap. Their provenance
    and the order in which they were fitted do not change its evidence.
    """
    k = len(panel)
    names = {row.tobytes(): i for i, row in enumerate(panel)}
    for word, (target, _, _) in paths.items():
        other = fitted[target].panel
        if len(other) != k:
            continue
        old = names.copy()
        added = []
        for row in other:
            if old.pop(row.tobytes(), None) is None:
                added.append(row)
                if len(added) > 2:
                    break
        if len(added) != 2:
            continue
        i, j = old.values()
        if np.array_equal(panel[i]+panel[j], added[0]+added[1]):
            yield word, i, j, _affected(panel[i], panel[j], panel[i] != added[0])


def _join_veto(mask, i, j, affected):
    """Record a shared label exchange. −1 denotes overlapping disputes."""
    for row, peer in ((i, j), (j, i)):
        old = mask[row]
        old[affected & (old != 0) & (old != peer+1)] = -1
        old[affected & (old == 0)] = peer+1


def _removal_ceiling(block, panel, mass):
    """An upper bound on the intact score at any refitted frequencies.

    Without the forward normalizers every density is a nonnegative
    polynomial in the draw weights. Bound every named multiplier by
    one, keeping the unassigned mass fixed. Restoring only the two
    terminal factors gives f_i*f_j <= (f_i+f_j)/2 for each pair,
    with unassigned multiplier one. Apply AM–GM across libraries,
    then maximize the remaining linear form over the simplex.

    Libraries with no evidence record zero named copies. Charging
    their two slots as unassigned is conservative. Both sequence
    and relative frequency penalties are nonpositive.
    """
    k, width = panel.shape
    scores, copies = _endpoint(block, panel, mass, ceiling=True)
    total = 2*block.weights.sum()
    if not total or not np.isfinite(scores).all() or not np.isfinite(copies).all():
        return math.inf
    unnamed = max(0., total-copies.sum())
    factor = min(1., (unnamed + copies.max()) / total)
    return (math.fsum(scores*block.weights) + .5*total*math.log(factor) - math.log(k*(k+1))
            + _ROUNDING*len(scores)*width)


def _fit_rank(candidate):
    return -candidate.intact, candidate.panel.tobytes()


class _Search:
    """Block-local panels, scalar results and transient sample scores.

    A bounded number of starts, edits, phase rewires and births per count plus
    one linear neighborhood at the best count. Each candidate costs O(TNLK²)
    for T frequency iterations. No candidate retains diploid scratch.
    Only the current inspection can own an N × L × K detailed result.
    """

    def __init__(self, block, mass, limit, context):
        self.block, self.mass = block, mass
        self.limit, self.context = limit, context
        self.length = block.observed.shape[1]
        self.prior = _CohortPrior(block, context)
        self.visited = {}
        self.offered = {}
        self.fitted = {}
        self.inspected = self.details = None
        self.by_count = np.full(limit + 1, -np.inf)
        self.omitted = {}
        # Every search can compete at K=1, including feedback starting
        # from a larger panel with no local proof of distinctness.
        self.evaluate(((self.block.weights @ self.contrast) > 0)[None], "pooled")

    @cached_property
    def contrast(self):
        table = self.block.copying[0]
        return np.maximum(table[..., 2], _FLOOR) - np.maximum(table[..., 0], _FLOOR)

    def omit(self, cause, size):
        if size:
            self.omitted[cause] = self.omitted.get(cause, 0) + size

    def _admit(self, panel):
        panel = _canonical(panel, self.length)
        k = len(panel)
        if k > self.limit:
            self.omit("count bound", 1)
            return None
        if self.block.row_room is not None and k > self.block.row_room:
            raise LargerPanel(k)
        return panel

    def evaluate(self, panel, origin):
        panel = self._admit(panel)
        if panel is None:
            return None
        return self._rank(panel, origin)

    def _rank(self, panel, origin):
        key = panel.tobytes()
        if key not in self.visited:
            result = _propose(self.block, panel, self.mass, self.prior, origin)
            self.visited[key] = result
            k = len(panel)
            self.by_count[k] = max(self.by_count[k], result.objective)
        return self.visited[key]

    def offer(self, starts):
        """Every supplied alternative reaches the full fit, even if rediscovered."""
        def add(panel, origin):
            panel = self._admit(panel)
            if panel is not None:
                self.offered.setdefault(panel.tobytes(), (panel, origin))
            return panel

        for panel in starts:
            add(panel, "supplied")
        if self.context is not None and self.context.covered:
            add(self.context.starts, "context")

    def inspect(self, candidate):
        # Adjacent edit and exchange comparisons often inspect
        # the same immutable fit. Keep at most one detailed result and
        # drop it before requesting the next one.
        if candidate is not self.inspected:
            self.details = None
            self.details = _inspect(self.block, candidate.panel, candidate.frequency, self.mass)
            self.inspected = candidate
        return self.details

    def refine(self, candidate):
        """Iterate coordinate edits and two-row within-block phase rewires to convergence."""
        for _ in range(_MAX_REFINE):
            panel = candidate.panel
            detail = self.inspect(candidate)
            odds = np.einsum("n,nlk->kl", self.block.weights, detail.log_odds) + prior_odds(panel, self.prior)
            gain = (1 - 2 * panel) * odds
            improve = gain > _ROUNDING
            changed = None
            if improve.any():
                joint = self.evaluate(panel ^ improve, "joint edit")
                if joint is not None and joint.objective > candidate.objective + _tie(candidate.objective):
                    changed = joint
                else:
                    trials = [joint] if joint is not None else []
                    if int(improve.any(axis=1).sum()) > 1:
                        row_gains = np.where(improve, gain, 0.0).sum(axis=1)
                        r_best = int(np.argmax(row_gains))
                        one_row = panel.copy()
                        one_row[r_best] ^= improve[r_best]
                        row_trial = self.evaluate(one_row, "row edit")
                        if row_trial is not None:
                            trials.append(row_trial)
                    best = gain.max()
                    tied = np.flatnonzero(gain >= best - _tie(best))
                    self.omit("tied edit", len(tied) - 1)
                    single = panel.copy()
                    single.flat[tied[0]] ^= 1
                    trial = self.evaluate(single, "single edit")
                    if trial is not None:
                        trials.append(trial)
                    if trials:
                        best_trial = max(trials, key=lambda c: c.objective)
                        if best_trial.objective > candidate.objective + _tie(candidate.objective):
                            changed = best_trial
            if changed is None and len(panel) >= 2:
                rewired = []
                for proposal, origin in _phase_rewire_candidates(
                        panel, detail, self.block.copying[0], self.block.map_work):
                    res = self.evaluate(proposal, origin)
                    if res is not None:
                        rewired.append(res)
                if rewired:
                    best_rw = max(rewired, key=lambda c: c.objective)
                    if best_rw.objective > candidate.objective + _tie(candidate.objective):
                        changed = best_rw
            del detail
            if changed is None:
                break
            candidate = changed
        else:
            self.omit("unexplored edit continuation", 1)
        return candidate

    @cached_property
    def split_evidence(self):
        return _split_evidence(self.block.copying[0])

    @cached_property
    def birth_cells(self):
        return _birth_cells(self.block.copying[0])

    def births(self, candidate):
        # Use empirical site odds to seed the incomplete word. Every
        # proposed complete row is ranked with the same whole-word law.
        return _proposals(self.block.copying[0], self.block.observed, self.birth_cells, candidate,
                          self.inspect(candidate), self.prior.base_odds, self.omit, self.block.map_work)

    def expand(self, candidate):
        """Nominate one generation of distinct residual sequences."""
        trials = []
        if len(candidate.panel) < self.limit:
            for row in self.births(candidate):
                kind = "residual pair" if row.ndim == 2 else "residual"
                trial = self.evaluate(np.vstack((candidate.panel, row)), kind)
                if trial is not None:
                    trials.append(trial)
            for panel in _split_panels(self.split_evidence, candidate, self.mass, self.prior,
                                       self.omit, growth=True, map_work=self.block.map_work):
                trial = self.evaluate(panel, "split")
                if trial is not None:
                    trials.append(trial)
        return trials

    def revisit(self, starts):
        """Challenge the supplied local frontier with the chromosome start.

        Every supplied panel reaches the full fit. Explore one more
        generation from their leading sequence to catch a row missed on
        both flanks. A second feedback round has its own updated evidence.
        """
        self.offer(starts)
        for panel, source in self.offered.values():
            self._rank(panel, source)
        # The pooled word is always a contender, even with no usable start.
        trial = self.refine(max(self.visited.values(), key=lambda c: c.objective))
        additions = self.expand(trial)
        if additions:
            self.refine(max(additions, key=lambda c: c.objective))
        return "one residual expansion"

    def grow(self, starts):
        # The pooled homozygote contrast and strongest single-sample
        # homozygote seed are complementary views of the same data.
        table = self.block.copying[0]
        contrast = self.contrast
        strength = np.abs(contrast).sum(axis=1)
        self.evaluate((contrast[np.argmax(strength)] > 0)[None], "observed")
        active = self.block.observed.any(axis=1)
        if active.sum() >= 2:
            self.evaluate(_shared_rows(np.maximum(table[..., :3], _FLOOR), active), "shared")
        self.offer(starts)
        for panel, origin in self.offered.values():
            self._rank(panel, origin)

        # A bad intermediate count is not a veto on a correlated pair of
        # births. Look through a second non-improving count, then expose
        # any further counts as unvisited rather than certifying them.
        stop = "count bound"
        evidence = np.full_like(self.by_count, -np.inf)
        for k in range(1, self.limit + 1):
            group = [x for x in self.visited.values() if len(x.panel) == k]
            if not group:
                # A joint proposal can skip this count.
                if any(len(x.panel) > k for x in self.visited.values()):
                    continue
                stop = "no distinct residual"
                break
            self.refine(max(group, key=lambda x: x.objective))
            if k == self.limit:
                break
            # Grow observation modes, including modes later identified
            # as damage. Only one nomination per count needs a full fit
            # here. Separability determines what can be named at release.
            candidate = min((x for x in self.visited.values() if len(x.panel) == k), key=self.rank)
            evidence[k] = self._profile(candidate.panel, candidate.origin).intact
            if k > 2:
                best = max(evidence[1:k-1])
                if math.isfinite(best) and max(evidence[k-1:k+1]) < best - _tie(best):
                    stop = "no improvement over two counts"
                    break
            self.expand(candidate)
        return stop

    def neighbors(self):
        """Pool evidence for a shared change or nearest-row merge.

        The fitted search handles direct removals within one neighborhood.
        """
        best = max(self.visited.values(), key=lambda x: x.objective)
        panel = best.panel
        if len(panel) == 1:
            return
        detail = self.inspect(best)
        odds = np.einsum("n,nlk->kl", self.block.weights, detail.log_odds)
        mosaic, omitted = _pooled_change(panel, detail.copies)
        del detail
        self.omit("tied endpoint changes", omitted)
        if mosaic is not None:
            self.evaluate(np.vstack((panel, mosaic)), "shared change")
        distance = _distances(panel)
        for i in range(len(panel)):
            reduced = np.delete(panel, i, axis=0)
            tied = np.flatnonzero(distance[i] == distance[i].min())
            self.omit("tied nearest merges", len(tied) - 1)
            j = tied[0]
            combined = odds[i] + odds[j]
            reduced[j - int(j > i)] = np.where(np.abs(combined) <= _ROUNDING, panel[j], combined > 0)
            self.evaluate(reduced, "merge")

    def exchanges(self):
        """Test phase exchanges on the resulting dictionary.

        A difference can belong to the opposite homologue. Move
        the edits of a closest pair x,y to each other partner z.
        Minimizing squared dosage error between x+z and y+w gives
        w=clip(x+z−y,0,1). This simply takes x where x and y differ,
        and z elsewhere. Score retaining z and merging it away.
        """
        best = max(self.visited.values(), key=lambda x: x.objective)
        panel = best.panel
        if len(panel) < 3:
            return
        distance = _distances(panel)
        a, b = np.unravel_index(np.argmin(distance), distance.shape)
        self.omit("tied exchange edges", int((distance == distance[a, b]).sum()) // 2 - 1)
        for x, y in ((a, b), (b, a)):
            edits = panel[x] != panel[y]
            for z in range(len(panel)):
                if z == x or z == y:
                    continue
                changed = panel.copy()
                changed[x] = np.where(edits, panel[x], panel[z])
                self.evaluate(changed, "exchange")
                self.evaluate(np.delete(changed, z, axis=0), "exchange merge")

    def _profile(self, panel, origin):
        key = panel.tobytes()
        if key not in self.fitted:
            self.fitted[key] = _score(self.block, panel, self.mass, self.prior, origin)
        return self.fitted[key]

    def profiles(self):
        """Fit each distinct nomination once and retain the visited count leaders."""
        for x in _contenders(self.visited.values(), self.by_count):
            self.offered.setdefault(x.panel.tobytes(), (x.panel, x.origin))
        for panel, origin in self.offered.values():
            self._profile(panel, origin)
        return self.fitted

    @staticmethod
    def rank(candidate):
        return -candidate.objective, candidate.panel.tobytes()

    def finish(self, stop):
        """Challenge the fitted leaders with repairs, replacements and removals."""
        fitted = self.profiles()
        rank = _fit_rank
        bank = {row.tobytes() for x in self.visited.values() for row in x.panel}
        bank.update(row.tobytes() for x in fitted.values() for row in x.panel)

        profile = self._profile

        def edited(seed):
            trial = self.refine(self._rank(seed.panel, seed.origin))
            return profile(trial.panel, trial.origin)

        leader = self._best_fit()
        table = self.block.copying[0]
        # All edits of the fitted panel must start from the same rows.
        # Selecting one carrier's addition first can hide an equally
        # likely split on its opposite homologue.
        for proposal in _split_panels(self.split_evidence, leader, self.mass, self.prior,
                                      self.omit, growth=False, map_work=self.block.map_work):
            trial = self._admit(proposal)
            if trial is not None:
                profile(trial, "split")
        # Revisit residuals after fitting frequencies. The row bank can
        # repair an existing word even when no new label can be admitted.
        evidence, _ = _endpoint(self.block, leader.panel, self.mass, leader.frequency)
        residual = _shared_residuals(table, leader, self.prior.base_odds, evidence, self.omit)
        bank.update(residual)
        for word in sorted(residual):
            trial = self._admit(np.vstack((leader.panel, np.frombuffer(word, dtype=np.int8))))
            if trial is not None:
                profile(trial, "shared residual")
        for i, row in _replacements(self.split_evidence[0], leader, self.mass, bank, self.prior, self.omit):
            changed = leader.panel.copy()
            changed[i] = row
            for alternative in (changed, np.vstack((leader.panel, row))):
                panel = self._admit(alternative)
                if panel is not None:
                    profile(panel, "row replacement" if len(panel) == len(changed) else "row addition")

        # Include the original candidate and the best proposed change.
        # The same full path fit judges every coordinated edit.
        updated = self._best_fit()
        for candidate in (leader,) if updated is leader else (leader, updated):
            alternative = self._admit(_paired_word(self.split_evidence, candidate, self.mass, self.prior))
            profile(alternative, "paired edit")
        leader = self._best_fit()
        # Score the whole single-drop neighborhood of the actual leader.
        # Carry co-leaders together or stop before trying their children.
        # At most one linear neighborhood per round, a linear number of
        # retained repairs overall and logarithmically many rounds.
        width = remaining = len(leader.panel)
        for _ in range(width.bit_length()):
            frontier = [c for c in fitted.values() if len(c.panel) > 1
                        and leader.intact - c.intact <= _tie(leader.intact)]
            work = sum(len(c.panel) for c in frontier)
            if not work:
                break
            if work > width or not remaining:
                self.omit("unexplored removal continuation", work)
                break
            removals = {}
            for parent in frontier:
                for i, weight in enumerate(parent.frequency):
                    panel = np.delete(parent.panel, i, axis=0)
                    removals.setdefault(panel.tobytes(), (weight, panel))

            # Visit the least occupied rows first to get a useful
            # floor early. Only work depends on this ordering. Until
            # a removal wins, today's best also bounds any future
            # runner-up. After a win keep the top two and all ties.
            eligible = []
            best = second = -math.inf
            for key, (_, panel) in sorted(removals.items(), key=lambda item: item[1][0]):
                c = fitted.get(key)
                if c is None:
                    floor = second if best > leader.intact + _tie(leader.intact) else best
                    if math.isfinite(floor):
                        # At a power of two the next leader can have
                        # twice this ulp. Keep that margin on the
                        # screen only. The final tie rule is unchanged.
                        floor -= 2.*_tie(floor)
                        if _removal_ceiling(self.block, panel, self.mass) < floor:
                            continue
                    c = _score(self.block, panel, self.mass, self.prior, "death", floor=floor)
                    if c is None:
                        continue
                eligible.append(c)
                second = max(second, min(best, c.intact))
                best = max(best, c.intact)
            eligible.sort(key=rank)
            peak = eligible[0].intact
            tied = [x for x in eligible if peak - x.intact <= _tie(peak)]
            # A winning removal can displace the parent *and* its runner-up.
            # Retain both leading scores for the margin. Only leaders
            # receive refinement, and all numerical ties stay together.
            retain = 2 if peak > leader.intact + _tie(leader.intact) else 1
            finalists = eligible[:max(retain, len(tied))]
            self.omit("other removal profiles", len(removals)-len(finalists))
            for x in finalists:
                fitted[x.panel.tobytes()] = x
            if len(tied) > remaining:
                self.omit("unexplored removal refinement", len(tied))
                break
            remaining -= len(tied)
            for x in tied:
                edited(x)
            smaller = self._best_fit()
            if smaller.intact <= leader.intact + _tie(leader.intact):
                break
            leader = smaller
        else:
            self.omit("unexplored removal continuation", int(len(leader.panel) > 1))

        return self.report(fitted, stop)

    def _best_fit(self):
        """Repairs compete on complete observation fits, before naming rows."""
        return min(self.fitted.values(), key=_fit_rank)

    def _resolve(self, room):
        """Find the named panel underlying each fitted observation model.

        A narrower refit is a contender in its own right. Discover it
        before resolving phase. Every edge loses at least one row, so
        composing the maps never needs recursion or a subset search.
        """
        fitted = self.fitted
        pending = {key: c.intact for key, c in fitted.items() if c.unsupported}
        links = {}
        while pending:
            peak = max(pending.values())
            high = [key for key, price in pending.items() if peak-price <= _tie(peak)]
            width = max(map(len, high))
            layer = [key for key in high if len(key) == width]
            children, new = {}, {}
            for key in layer:
                c = fitted[key]
                panel = np.delete(c.panel, c.unsupported, axis=0)
                child = panel.tobytes()
                children[key] = child
                if child not in fitted:
                    new[child] = panel
            if len(new) > room:
                break
            links.update(children)
            room -= len(new)
            for panel in new.values():
                self._profile(panel, "erasure repair")
            for key, child in children.items():
                price = pending.pop(key)
                if fitted[child].unsupported and child not in links:
                    pending[child] = max(price, pending.get(child, fitted[child].intact))

        paths = {key: (key, (), None) for key, c in fitted.items() if c.distinguishable}
        for key in sorted(links, key=len):
            child = links[key]
            if child not in paths:
                continue
            target, route, ambiguity = paths[child]
            c = fitted[key]
            labels = tuple(route[i] for i in c.labels) if route else c.labels
            if c.loss_ambiguous is not None:
                ambiguity = np.zeros_like(fitted[target].panel, bool) if ambiguity is None else ambiguity.copy()
                np.logical_or.at(ambiguity, list(labels), c.loss_ambiguous)
            paths[key] = target, labels, ambiguity
        # A reduced word can be reached through several observation
        # dictionaries. Only those attaining its best price participate
        # in either the phase comparison or the released uncertainty.
        best = {}
        for key, (target, _, _) in paths.items():
            best[target] = max(best.get(target, -math.inf), fitted[key].intact)
        for key in list(paths):
            high = best[paths[key][0]]
            if high - fitted[key].intact > _tie(high):
                del paths[key]
        return paths, room, pending

    def _evidence(self, c):
        # A sequence code trained on these observations cannot provide
        # independent evidence for a connection within the dictionary.
        external = self.prior.external
        outside = 0. if external is None else float(external.log_mass(c.panel).sum())
        return c.log_likelihood + c.frequency_prior + outside

    def _challenge(self):
        """Exchange ends of named founders, keeping their observation modes together.

        Explore a tied layer together or withhold the untested connections.
        The original search allows one new reduction per row. Every new
        phase fit also earns its own reduction, within the same linear budget.
        """
        fitted = self.fitted
        # Fund each rejected proposal's first contraction, plus a
        # full descent of the widest panel. Each new phase hypothesis
        # likewise has one direct contraction available.
        width = max(len(c.panel) for c in fitted.values())
        space = width + sum(bool(c.unsupported) for c in fitted.values())
        # Each examined mode can require one sweep per pair of
        # names. Charge the complete tied layer before inspecting
        # any member. Across all improving and tied leaders this
        # bounds partner sweeps by O(width³ log² width).
        screens = width * width.bit_length()**2
        unexamined = False
        remaining = len(self._best_fit().panel)
        tested, doubts, measured = set(), {}, {}
        while True:
            paths, space, pending = self._resolve(space)
            peak = max(fitted[key].intact for key in paths)
            keys = [key for key in paths if key not in tested and peak-fitted[key].intact <= _tie(peak)]
            if not keys:
                break
            work = sum(len(fitted[key].panel) for key in keys)
            if work > screens:
                self.omit("unexamined phase leaders", len(keys))
                unexamined = True
                break
            screens -= work
            tested.update(keys)
            new, comparisons, challenged = {}, {}, {}
            words = {word: word for word in fitted}
            incomplete = False
            attempts = 0
            for key in keys:
                c = fitted[key]
                target, labels, loss = paths[key]
                h = fitted[target].panel
                groups = np.asarray(labels, dtype=int) if labels else np.arange(len(h))
                # Without agreement on a base the grouping cannot use it
                # as evidence of physical continuity.
                dispute = np.zeros_like(h, bool) if loss is None else loss.copy()
                if labels:
                    np.logical_or.at(dispute, groups, c.panel != h[groups])
                changes = _phase_challenges(self.block, c, h, groups, dispute, self.mass, self.split_evidence[0])
                for i, j, flip, unlinked in changes:
                    attempts += 1
                    distinct = h[i] != h[j]
                    affected = distinct if flip is None else _affected(h[i], h[j], flip)
                    if key not in challenged:
                        challenged[key] = np.zeros_like(h, np.int32)
                    _join_veto(challenged[key], i, j, distinct & unlinked)
                    if flip is None:
                        incomplete = True
                    if incomplete:
                        continue
                    trial = _exchange(c.panel, groups, i, j, flip, self.length)
                    if trial is None:
                        incomplete = True
                        continue
                    word = trial.tobytes()
                    if word not in fitted:
                        new[word] = trial
                        if len(new) > remaining:
                            incomplete = True
                            continue
                    # Reuse the same panel bytes in every comparison.
                    canonical = words.setdefault(word, word)
                    comparisons.setdefault(key, []).append((canonical, i, j, affected))

            if incomplete:
                for key, mask in challenged.items():
                    if mask.any():
                        doubts[key] = mask
                self.omit("untested phase exchanges", attempts)
                break
            measured.update(comparisons)
            for trial in new.values():
                self._profile(trial, "phase exchange")
            remaining -= len(new)
            space += len(new)
            if not new:
                break

        # Apply measured exchanges once the winning observation
        # models are known. A discarded route to the same panel
        # cannot cast an extra vote against just one co-leader.
        for key in tested.intersection(paths):
            source = fitted[key]
            if peak-source.intact > _tie(peak):
                continue
            panel = fitted[paths[key][0]].panel
            for word, i, j, affected in chain(
                    measured.get(key, ()), _fitted_swaps(panel, fitted, paths)):
                if word not in paths:
                    continue
                rival = fitted[word]
                if peak-rival.intact <= _tie(peak):
                    # The conditional distributions of co-leaders
                    # contribute to consensus without a separate veto.
                    continue
                if self._evidence(source)-self._evidence(rival) < math.log((1.-WITHHOLD)/WITHHOLD)-_ROUNDING:
                    if key not in doubts:
                        doubts[key] = np.zeros_like(panel, np.int32)
                    _join_veto(doubts[key], i, j, affected)

        # A panel may win on an expanded set of observational modes.
        # Fold their frequencies, but never discard their fitted histories.
        # Equal-price paths into one representative contribute one score.
        self.omit("unexplored erasure repairs", len(pending))
        summary = dict(fitted)
        sources, pools = {}, {}
        for key, (target, _, _) in paths.items():
            pools.setdefault(target, []).append(key)
        for target, pool in pools.items():
            # Compare every path to the same maximum. A chain of
            # pairwise near-ties must not depend on insertion order.
            key = min(pool, key=lambda q: (-fitted[q].intact, q))
            c = fitted[key]
            highest = c.intact
            prior = fitted[target]
            phase = loss = None
            for contributor in pool:
                ambiguity = paths[contributor][2]
                if ambiguity is not None:
                    loss = ambiguity if loss is None else loss | ambiguity
                peers = doubts.get(contributor)
                if peers is not None:
                    if phase is None:
                        phase = peers.copy()
                    else:
                        conflict = (phase != 0) & (peers != 0) & (phase != peers)
                        np.copyto(phase, peers, where=phase == 0)
                        phase[conflict] = -1
            if key != target:
                sources[target] = key
                labels = paths[key][1]
                frequency = np.bincount(labels, weights=c.frequency, minlength=len(prior.panel))
                prior = replace(prior, frequency=frequency, labels=labels, objective=highest,
                                profiled_rows=len(c.panel))
            summary[target] = replace(prior, loss_ambiguous=loss, phase_peer=phase)
        ordered = sorted(summary.values(), key=self.rank)
        if sources:
            indices = {c.panel.tobytes(): i for i, c in enumerate(ordered)}
            for target, key in sources.items():
                i = indices[target]
                ordered[i] = replace(ordered[i], mode_source=indices[key])
        # A refitted child can beat its parent. The parent's price is
        # not a ceiling. If any required contraction remains unpriced
        # we cannot certify the winner or either margin.
        return ordered, math.inf if pending or unexamined else -math.inf

    def report(self, fitted, stop):
        ordered, unresolved = self._challenge()
        self.omit("nomination only", len(self.visited.keys() - fitted.keys()))
        self.by_count.fill(-np.inf)
        for c in ordered:
            k = len(c.panel)
            self.by_count[k] = max(self.by_count[k], c.objective)
        self.omit("unvisited counts", self.limit - len({len(c.panel) for c in ordered}))
        top = ordered[0].objective
        tied = sum(top - x.objective <= _tie(top) for x in ordered)
        # Empty counts beyond the largest tested word set carry no
        # information. Preserve the scientific bound in the report.
        by_count = self.by_count[:1 + max(len(c.panel) for c in ordered)].copy()
        return PanelSearch(tuple(ordered), by_count, tied, tuple(self.omitted.items()), len(ordered),
                           stop, self.limit, unresolved)


def search_panel(block: LocalBlock, *, max_founders, mass, starts=(), context=None, feedback=False,
                 initial=False):
    """Search one canonical, active discovery projection.

    starts are competing binary K × L panels including the incumbent.
    Context supplies outside-only row probabilities and optional concrete
    templates. The caller schedules independent blocks, and block.map_work
    divides the copying calculations into sample batches. One writer owns
    the archive. Evolving a panel depends on the preceding fit.
    The initial all-sample fit profiles independent nominations to
    estimate copy exposure. Selection explores the full neighborhood
    under the resulting pooled mass. Feedback brings external starts.
    """
    if max_founders < 1:
        raise ValueError("need a positive founder count bound")
    if not np.any(block.observed):
        raise ValueError("search requires observed cells on the active projection")
    search = _Search(block, mass, max_founders, context)
    if initial:
        search.offer(starts)
        return search.report(search.profiles(), "independent training nominations")
    if feedback:
        stop = search.revisit(starts)
    else:
        stop = search.grow(starts)
        search.neighbors()
        search.exchanges()
        search.refine(max(search.visited.values(), key=lambda c: c.objective))
    return search.finish(stop)
