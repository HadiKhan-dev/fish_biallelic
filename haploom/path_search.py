"""Find coherent chromosome paths using the conditional ordered-pair likelihood.

Local row labels can repeat, disappear or exchange over an interval. Sample
co-occurrences suggest connections. Only a complete score compares them.
"""

from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property
from math import fsum, lgamma, log

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from . import path_sum
from .local_copy import REDRAWS_PER_MORGAN
from .read_dependence import _view

# Within a discovery block keep the same transfer resolution for all
# targets. At 0.1 cM the diploid chance of a redraw is about 0.4%.
_TRANSFER_MORGANS = .001
# Below the resolution at which numeric differences affect reported support.
_SCORE_TOLERANCE = 1.e-7
# A stop on the number of updates is computational, never evidence of agreement.
_FREQUENCY_UPDATES = 16
_FREQUENCY_TOLERANCE = 1.e-6


@dataclass(frozen=True)
class Grid:
    """Only informative blocks, with disjoint bins in retained-site order.

    Pair log likelihoods are packed by bin, then by local row pair. The
    last local row is the unexplained homologue. spans[b] indexes bins
    whose evidence must be withheld together for a whole-block prediction.
    """

    pair: np.ndarray            # marginal bin scores for proposal summaries
    offsets: np.ndarray         # first pair per bin and final stop
    rows: np.ndarray            # local named count per bin
    reset: np.ndarray           # per-copy redraw between consecutive bins
    spans: np.ndarray           # [start, stop) per local block
    starts: np.ndarray          # bin starts in the concatenated site axis
    mass: float                 # unexplained mass in the signed local model
    transfer: np.ndarray        # log T00,T01 for each ordered pair, across all bins
    map_work: object = map
    basis: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    mesh_limit: int | None = None
    archive: tuple = ()
    families: tuple = ()  # (first bin, complete tied child path matrices) for this join

    observed: np.ndarray | None = None  # local block × library, all present if omitted

    @cached_property
    def fitting_samples(self):
        """Integrate a completely unseen history to one before fitting.

        An empty library has no frequency evidence. Counting its expected
        prior draws would change both the update and the count penalty.
        A single observation retains the complete span with all map gaps.
        """
        if self.observed is None:
            return np.arange(len(self.transfer))
        return np.flatnonzero(self.observed.any(axis=0))

    @cached_property
    def initial(self):
        """One fitted hierarchical start for this set of local emissions."""
        return fit(self, seed(self))

    def args(self, paths, frequency):
        # A repeated local row still has just one allele at a site.
        # Keep the prepared layout even after whole-column selections.
        labels = np.empty((len(paths), paths.shape[1]+1), dtype=np.int64)
        labels[:, :-1], labels[:, -1] = paths, self.rows
        p = np.append((1. - self.mass)*frequency, self.mass)
        return self.transfer, self.offsets, labels, p, self.reset

    @cached_property
    def log_floor(self):
        """Bound every local row once, including rows absent from a smaller panel."""
        return path_sum._log_floor(self.transfer, self.offsets, self.reset, self.map_work)

    def messages(self, panel, **kw):
        if kw.get("swaps"):
            kw["swap_members"] = self.fitting_samples
        return path_sum.analyze(*self.args(panel.paths, panel.frequency), map_work=self.map_work,
                                full_floor=self.log_floor, basis=self.basis, **kw)


def _through(left, transfer):
    """Propagate log pair mass through a bin with the entry role on copy one."""
    return np.logaddexp(left + transfer[..., 0], (left + transfer[..., 1]).swapaxes(-1, -2))


def _carrier(pair):
    """One random homologue, irrespective of which one carried the read."""
    return .5 * (pair.sum(axis=-1) + pair.sum(axis=-2))


def _boundaries(morgans, sites):
    """Return projected coordinates and bin cuts, also for an isolated leader.

    A plateau shared by blocks needs its own end group on each side.
    Otherwise the bin centers include moving flanks, allowing a redraw at
    equal map positions. Look on the full retained axis so missing markers
    or a held-out neighbor cannot change this block's partition.
    """
    x = morgans[sites]
    span = x[-1] - x[0]
    parts = max(1, int(np.ceil(span / _TRANSFER_MORGANS - 1.e-10)))
    if parts == 1:
        group = np.ones(len(x), np.int8)
    else:
        # Symmetric grid. Exact interior boundaries get their own group
        # so reflection does not choose a side. Never allocate by map span.
        phase = parts * (x - x[0]) / span
        nearest = np.rint(phase)
        edge = (np.abs(phase-nearest) <= 1.e-9) & (nearest > 0) & (nearest < parts)
        group = np.where(edge, 2*nearest, 1 + 2*np.clip(np.floor(phase), 0, parts-1))
    # An exact repeat encodes a zero gap. Preserve even short positive gaps.
    a, b = sites[0], sites[-1]
    if a > 0 and morgans[a-1] == x[0]:
        group[x == x[0]] = 0
    if b+1 < len(morgans) and morgans[b+1] == x[-1]:
        group[x == x[-1]] = 2*parts
    return x, np.r_[0, 1 + np.flatnonzero(np.diff(group)), len(x)]


def partition(morgans, blocks, map_work):
    """Place all cuts on the original map and local evidence, once per block."""
    from .path_data import donor_cuts

    def infer(block):
        x, bounds = _boundaries(morgans, block.indices)
        return donor_cuts(REDRAWS_PER_MORGAN*np.diff(x), bounds, block.selected, _SCORE_TOLERANCE)

    return tuple(map_work(infer, blocks))


def prepare(data, blocks, morgans, mass, map_work, cuts=None):
    """Build one packed matrix. Each sample and site supplies one factor."""
    from .path_data import pack_scores

    if cuts is None:
        cuts = partition(morgans, blocks, map_work)
    coordinates = [morgans[b.indices] for b in blocks]
    ends = np.cumsum([len(c)-1 for c in cuts])
    spans = np.column_stack((np.r_[0, ends[:-1]], ends))
    origins = np.cumsum([0] + [len(x) for x in coordinates[:-1]])
    starts = np.concatenate([a+c[:-1] for a,c in zip(origins,cuts)])
    centers = np.concatenate([.5*(x[c[:-1]]+x[c[1:]-1]) for x,c in zip(coordinates,cuts)])
    reset = -np.expm1(-REDRAWS_PER_MORGAN * np.diff(centers))
    rows = np.repeat([len(b.selected.calls) for b in blocks], np.diff(spans).ravel())
    offsets = np.r_[0, np.cumsum((rows+1)**2)]
    n = len(data.observed)
    pair = np.empty((n, offsets[-1]))
    transfer = np.empty((*pair.shape, 2))
    plans = [(block.selected, block.indices, c, offsets[a:b+1])
             for block, c, (a, b) in zip(blocks, cuts, spans, strict=True)]
    seen = pack_scores(data, plans, transfer, map_work, pair=pair)
    return Grid(pair, offsets, rows, reset, spans, starts, mass, transfer, map_work, observed=seen)


@dataclass(frozen=True)
class Panel:
    """One scored arrangement. Frequencies are conditional on named draws."""

    paths: np.ndarray           # bin × named chromosome
    frequency: np.ndarray
    score: float
    log_likelihood: np.ndarray
    converged: bool
    sweeps: int
    untested: tuple[tuple[int, int], ...] = ()  # disputed (row, first right bin)
    tied_origins: tuple[tuple[int, float, tuple[int, ...]], ...] = ()  # rival, gap, best omissions
    # Until the common count contest, carry only the phases that passed
    # that particular private test. Afterwards prices index the archive.
    admitted: tuple | None = None
    prices: tuple[tuple[int, float], ...] | None = None
    prefix_limit: int = 0     # distinct greedy admissions of an incoming mesh
    unpriced: tuple[int, ...] = ()  # unresolved owner comparisons, indexed in rivals

    def comparisons(self, rivals):
        """Independent archive positions and scores on this panel's scale.

        A raw fixed-width fit uses the supplied fit scores. Each subsequent
        count or owner contest names its eligible opponents explicitly.
        Appending a historical nomination never promotes it to a vote.
        """
        if self.prices is not None:
            return dict(self.prices)
        return {i: p.score for i, p in enumerate(rivals) if len(p.frequency) == len(self.frequency)}

    def co_winners(self, rivals):
        """Distinct fitted ties and stronger unfinished challenges."""
        seen = {_signature(self.paths)}
        for i, price in self.comparisons(rivals).items():
            if i in self.unpriced or price < self.score-_SCORE_TOLERANCE:
                continue
            other = rivals[i]
            key = _signature(other.paths)
            if key not in seen:
                seen.add(key)
                yield i, other

    def frequency_trace(self):
        return dict(converged=bool(self.converged), sweeps=self.sweeps)


def _bound(log_likelihood, frequency, draws):
    """A variational bound with Jeffreys' simplex prior and P(K)=1/(K(K+1)).

    Keep the fitted copying posterior fixed. Integrate its expected log
    draw counts against a Dirichlet prior and subtract the log draw
    probabilities already in the likelihood. This is a bound, not exact
    marginalization over all possible frequency-dependent histories.
    """
    k = len(frequency)
    named = draws[:-1]
    correction = lgamma(.5*k) - lgamma(.5*k + fsum(named))
    correction += fsum(lgamma(.5+d) - lgamma(.5) - d*log(p) for p,d in zip(frequency,named))
    return fsum(log_likelihood) + correction - log(k*(k+1))


def _row_code(grid):
    """One uniform dictionary label per block for a named chromosome."""
    return fsum(map(log, grid.rows[grid.spans[:, 0]]))


def _continuity(grid):
    """Log stay probability and extra cost of a switch at every cut.

    _row_code supplies uniform starts at dictionary boundaries,
    _shared_labels their joint correction. Within a dictionary
    a plateau has one bin, so an internal redraw has positive mass.
    """
    internal = np.ones(len(grid.reset), bool)
    internal[grid.spans[1:,0]-1] = False
    r = grid.reset[internal]
    redraw = r/grid.rows[1:][internal]
    stay = np.log((1.-r) + redraw)
    penalty = np.zeros(len(grid.reset))
    penalty[internal] = stay - np.log(redraw)
    return float(stay.sum()), penalty


def _path_prior(grid, paths):
    """Unordered distinct paths with uniform local starts and sparse redraws."""
    k = paths.shape[1]
    stay, penalty = _continuity(grid)
    changes = (paths[1:] != paths[:-1]).sum(axis=1)
    return lgamma(k+1) + k*(stay-_row_code(grid)) - float(penalty @ changes)


def _row_charge(grid, k, *, multiplicity=1):
    """Independent dictionary starts and count cost, in nats.

    Only the fixed-path shadow discounts the start code here. A complete
    omission restores the ordering factor after pricing the full path.
    """
    return max(0., _row_code(grid)-log(multiplicity)) + log((k+1)/(k-1))


@njit(cache=True, nogil=True)
def _label_direction(paths, cuts, rows, reset, reverse):
    """Log ratios of the joint prior to uniform labels in one direction.

    For each incoming label, either the n copies choose independently
    or they share a uniform destination and redraw independently with
    probability r. With R possible targets, A = r + (1-r)R and t[j]
    copies using target j, the group ratio to independent draws is

        (R + sum_j A**t[j] r**(n-t[j])) / (2R).

    Bucket positions by source, then count their occupied targets.
    Removing one position changes only that group. Visit each position
    and occupied pair a constant number of times, O(BK + max R) work
    and O(K + max R) scratch. Leave unvisited buckets empty across cuts.
    """
    k = paths.shape[1]
    width = rows.max()
    head = np.full(width, -1, np.int64)
    link = np.empty(k, np.int64)
    counts = np.zeros(width, np.int64)
    labels = np.empty(k, np.int64)
    delta = np.empty(width)
    terms = np.empty(k+1)
    except_one = np.empty(k+1)
    redraw = np.empty(k+1)
    redraw[0] = 0.  # log(r**0), including on a map plateau
    result = np.zeros(k+1)
    for cut in cuts:
        before, after = (cut, cut-1) if reverse else (cut-1, cut)
        x, y = paths[before], paths[after]
        r, size = reset[cut-1], rows[after]
        jump = log(r) if r > 0. else -np.inf
        common = log(r + (1.-r)*size)
        uniform = log(size)
        for h in range(k):
            redraw[h+1] = (h+1)*jump
            link[h], head[x[h]] = head[x[h]], h
        for h in range(k):
            if head[x[h]] != h:
                continue
            head[x[h]] = -1
            if link[h] < 0:
                continue  # a singleton and its omission have unit ratio
            n = distinct = 0
            pos = h
            while pos >= 0:
                j = y[pos]
                if counts[j] == 0:
                    labels[distinct] = j
                    distinct += 1
                counts[j] += 1
                n += 1
                pos = link[pos]

            # Aggregate unused destinations. For each occupied one,
            # distinguish dropping its own member from losing a peer.
            unused = log(size-distinct) if size > distinct else -np.inf
            whole = np.logaddexp(uniform, unused + redraw[n])
            terms[distinct] = np.logaddexp(uniform, unused + redraw[n-1])
            for i in range(distinct):
                j = labels[i]
                t = counts[j]
                whole = np.logaddexp(whole, t*common + redraw[n-t])
                terms[i] = t*common + redraw[n-t-1] if t < n else -np.inf
                delta[j] = (t-1)*common + redraw[n-t]
                counts[j] = 0
            result[0] += whole - uniform - log(2.)
            path_sum._leave_one_out(terms[:distinct+1], except_one)
            for i in range(distinct):
                j = labels[i]
                delta[j] = np.logaddexp(delta[j], except_one[i]) - whole
            pos = h
            while pos >= 0:
                result[pos+1] += delta[y[pos]]
                pos = link[pos]
    result[1:] += result[0]
    return result


def _shared_labels(grid, paths):
    """Whole panel and each named omission, mixing directions once per panel."""
    args = (_view(paths, np.int64), _view(grid.spans[1:, 0], np.int64),
            _view(grid.rows, np.int64), _view(grid.reset, np.float64))
    return np.logaddexp(_label_direction(*args, False), _label_direction(*args, True)) - log(2.)


def _omission_refunds(grid, paths, sharing_delta):
    """Log prior change for removing each word from an unordered panel.

    The m! orders become (m-1)!. Undo the entire independent path,
    including its internal redraws. The refund can be negative. Each
    sharing delta compares the remaining owners to the reference panel.
    """
    m = paths.shape[1]
    stay, penalty = _continuity(grid)
    switches = penalty @ (paths[1:] != paths[:-1])
    return _row_charge(grid, m) - log(m) - stay + switches + sharing_delta


def _private_prices(grid, paths, sharing=None):
    """Negative log probability of each specified path given its peers, plus count cost.

    Marginalizing one draw leaves the remaining group law unchanged.
    The directional mixtures for all paths and all but one give the
    conditional log cost. A specified path has no permutation bonus.
    """
    if sharing is None:
        sharing = _shared_labels(grid, paths)
    return _omission_refunds(grid, paths, sharing[1:] - sharing[0]) + log(paths.shape[1])


def _count_evidence(larger, smaller, margin, private, *, gain=None):
    """Sensitivity of the total gain at the two fitted panels, in nats.

    Removing person i subtracts their marginal log likelihood difference.
    Hold both posteriors and the variational penalty fixed. With
    Dirichlet(1,...,1) person weights scaled to sum to N, the variance
    of the weighted gain is N² Var(d)/(N+1). Neither calculation refits
    founder frequencies or recomputes the shared donor contrast.
    """
    if gain is None:
        gain = larger.score-smaller.score
    d = larger.log_likelihood-smaller.log_likelihood
    n = len(d)
    return dict(count_margin=margin, novelty=private, total_gain=gain,
                omission_range=[float(gain-d.max()), float(gain-d.min())],
                weight_sd=float(n*np.sqrt(d.var()/(n+1))))


def _roster_score(grid, panel, sharing=None):
    """Observed score for complete words, allowing shared dictionary labels."""
    if sharing is None:
        sharing = _shared_labels(grid, panel.paths)
    return panel.score + float(sharing[0])


def _separation(grid, blocks, data, gaps, larger, smaller, check=None):
    """Is a larger set supported as distinct founders?

    Price both complete panels under the same local sharing law. For
    each word, compare its sequence against a single shared mosaic
    of the other words in the proposed arrangement. A splice can
    expose a previously intact-looking word as a mosaic. Both
    contrasts use the same markers.
    Require support from each without adding their evidence.
    """
    from .path_novelty import novelty

    sharing = _shared_labels(grid, larger.paths)
    gain = _roster_score(grid, larger, sharing) - _roster_score(grid, smaller)
    if gain < -_SCORE_TOLERANCE:
        return gain, None
    evidence = check if check is not None else novelty(data, blocks, grid, larger, gaps)
    prices = _private_prices(grid, larger.paths, sharing)
    contrast = evidence.contrast
    # An introduced word is specified by the proposed change. But
    # repairing old words can also expose any member as a shared
    # transmission. In that unordered comparison every possible
    # omission replaces m! arrangements by (m-1)!, hence the mean.
    known = set(_signature(smaller.paths))
    new = [i for i, word in enumerate(larger.paths.T) if word.tobytes() not in known]
    if not new:
        return -_row_charge(grid, len(contrast)), 0.
    margins = contrast-prices
    weakest = min(new, key=margins.__getitem__)
    joint = log(len(margins)) - np.logaddexp.reduce(-margins)
    return min(gain, joint, margins[weakest]), float(contrast[weakest])


def _frequency_step(frequency, update, previous):
    """Extrapolate a frequency update within the EM ascent region.

    Measure the secant slope in the diagonal multinomial metric at
    the new weights. With slope r the linear extrapolation factor is
    r/(1-r), restricted to [0, min(update/frequency)]. In this interval
    KL(update || proposal) <= KL(update || frequency), preserving
    positivity and ascent of the log posterior in log odds.
    """
    if previous is None:
        return update
    start, target = previous
    step = frequency-start
    weight = step/update
    gain = max(0., float(weight @ (update-target)))
    # The preceding update had a nonzero residual, so step is nonzero.
    factor = gain / max(float(weight @ step)-gain, gain*float(np.max(frequency/update)))
    proposal = update + factor*(update-frequency)
    return proposal/fsum(proposal)


def fit(grid, paths):
    """Fit the conditional frequencies, then score this panel once.

    In log odds relative to any one path the Jacobian is the product of
    the frequencies. Jeffreys' prior thus adds half a log frequency per
    path. The EM step uses expected starts and all fresh draws, including
    same-path redraws. A uniform start makes this finite fit independent
    of the nomination. Only the last visit supplies the integrated bound.
    """
    k = paths.shape[1]
    frequency = np.full(k, 1./k)
    # Reuse one projection for the cells not covered by the centered
    # basis. Collapsing a plateau requires the original log operators.
    capacity = len(paths)
    if grid.basis is not None and np.all(grid.reset > 0.):
        active = ~np.isfinite(grid.basis[1])
        capacity = int(np.count_nonzero(active, axis=1).max(initial=0))
        del active
    packed = path_sum.fit_cache(len(grid.transfer), capacity, k, members=grid.fitting_samples)
    previous = None
    for count in range(1, _FREQUENCY_UPDATES+1):
        state = path_sum.analyze(*grid.args(paths, frequency), map_work=grid.map_work,
                                 packed=packed, basis=grid.basis)
        expected = state.draws[:-1] + .5
        update = expected / fsum(expected)
        done = np.linalg.norm(update-frequency) <= _FREQUENCY_TOLERANCE
        if done or count == _FREQUENCY_UPDATES:
            break
        proposal = _frequency_step(frequency, update, previous)
        previous = frequency, update
        frequency = proposal
    score = _bound(state.log_likelihood, frequency, state.draws) + _path_prior(grid, paths)
    return Panel(paths, frequency, score, state.log_likelihood, bool(done), count)


def _profile(ll, count):
    """Sample-specific deviations from the local carrier frequencies.

    Constant and empty samples cannot bridge gaps. This projection only
    proposes links. It discards information about which rows co-occur as
    a pair, so marginal ties must be challenged with the full likelihood.
    """
    k = ll.shape[1]
    active = np.ptp(ll, axis=(1,2)) > _SCORE_TOLERANCE
    pairs = np.exp(ll - ll.max(axis=(1,2), keepdims=True))
    pairs /= pairs.sum(axis=(1,2), keepdims=True)
    weights = pairs.sum(axis=2)
    rows = np.arange(k)
    if k > count:
        # Posterior probability of at least one copy. A homozygote
        # contributes one carrier, not two independent observations.
        support = 2*weights - np.diagonal(pairs, axis1=1, axis2=2)
        rows = np.sort(np.argsort(-support[active].sum(axis=0), kind="stable")[:count])
    if np.any(active):
        weights[active] -= weights[active].mean(axis=0)
    weights[~active] = 0.
    return rows, weights[:,rows]


def _link(x, y):
    """Maximum weight surjection. On the wider side every path continues.

    Unconstrained columns take their strongest partner. Covering every
    remaining partner costs the loss relative to that free choice. A
    rectangular assignment minimizes those losses simultaneously.
    """
    affinity = x.T @ y
    transpose = x.shape[1] > y.shape[1]
    if transpose:
        affinity = affinity.T
    target = affinity.argmax(axis=0)
    loss = affinity.max(axis=0) - affinity
    i,j = linear_sum_assignment(loss)
    target[j] = i
    source = np.arange(len(target))
    return (source,target) if transpose else (target,source)


def seed(grid, count=None):
    """Propose one local name per block, using all its observation bins."""
    def likelihood(i):
        start, stop = grid.spans[i]
        k = grid.rows[start]
        e = grid.pair[:,grid.offsets[start]:grid.offsets[stop]].reshape(len(grid.pair),-1,k+1,k+1)
        return e[:,:,:k,:k].sum(axis=1)

    width = grid.rows.max()
    if count is not None:
        width = min(count, width)
    names = _carrier_tree(len(grid.spans), width, likelihood)
    return np.repeat(names, np.diff(grid.spans, axis=1).ravel(), axis=0)


def _carrier_tree(blocks, width, likelihood):
    """Merge balanced carrier profiles and trace each input's slots once."""
    paths = np.empty((blocks, width), np.int64)
    # Every interior boundary is the midpoint of exactly one merge.
    links = np.empty((blocks-1, width, 2), np.int64)

    def merge(first, stop):
        if stop-first == 1:
            rows, profile = _profile(likelihood(first), width)
            paths[first, :len(rows)] = rows
            return profile
        mid = (first+stop)//2
        x, y = merge(first, mid), merge(mid, stop)
        i, j = _link(x, y)
        links[mid-1, :len(i), 0], links[mid-1, :len(j), 1] = i, j
        # Share each profile across any repeated continuations. Otherwise a
        # long identical tract would contribute once for every duplicate.
        return x[:, i]/np.bincount(i)[i] + y[:, j]/np.bincount(j)[j]

    merge(0, blocks)
    del merge  # Break the recursive closure before a wider proposal can release this grid.
    # Each link covers its wider child. Propagate only the final slots.
    stack = [(0, blocks, np.arange(width))]
    while stack:
        first, stop, slots = stack.pop()
        if stop-first == 1:
            paths[first] = paths[first, slots]
        else:
            mid = (first+stop)//2
            left, right = links[mid-1, slots].T
            stack.append((first, mid, left))
            stack.append((mid, stop, right))
    return paths


def _relabel(paths, cut, i, j):
    """Exchange the complete suffix on two paths. Parent remains untouched."""
    other = paths.copy()
    other[cut:, [i, j]] = other[cut:, [j, i]]
    return other


def _signature(paths):
    # Ignore arbitrary display order, preserve row correspondence at every bin.
    return tuple(sorted(row.tobytes() for row in paths.T))


def _record(trial, operation, accepted, **kw):
    return dict(operation=operation, count=len(trial.frequency), score=trial.score,
                accepted=bool(accepted), **trial.frequency_trace(), **kw)


def _nominate(scores):
    """First representative within score tolerance on the last axis.

    A nomination chooses work. It never resolves a tie in the fitted
    objective. Identity still probes every distinct suffix connection.
    """
    return np.argmax(scores >= scores.max(axis=-1, keepdims=True) - _SCORE_TOLERANCE, axis=-1)


@njit(cache=True, nogil=True)
def _swap_choices(changes, paths, penalty, tolerance):
    """One scan per unordered pair. Only the two cut edges change cost."""
    bins, k = paths.shape
    cuts = np.full((k, k), -1, np.int64)
    gains = np.empty((k, k))
    work = np.empty(bins)
    for i in range(k):
        for j in range(i):
            first, last = 0, bins-1
            while first < last and paths[first, i] == paths[first, j]:
                first += 1
            while first < last and paths[last, i] == paths[last, j]:
                last -= 1
            if first >= last:
                continue
            peak = -np.inf
            for b in range(first, last):
                left, right = paths[b], paths[b+1]
                delta = (int(left[i] == right[j]) - int(left[i] == right[i])
                         + int(left[j] == right[i]) - int(left[j] == right[j]))
                work[b] = changes[b, j, i] + penalty[b]*delta
                peak = max(peak, work[b])
            # Keep the first cut within the same absolute score tolerance.
            for b in range(first, last):
                if work[b] >= peak - tolerance:
                    cuts[j, i], gains[j, i] = b+1, work[b]
                    break
    return cuts, gains


def _best_swaps(changes, paths, penalty=None):
    """An identical prefix or suffix only renames the same unordered paths."""
    if penalty is None:
        penalty = np.zeros(len(changes))
    cuts, gains = _swap_choices(changes, np.ascontiguousarray(paths, np.int64), penalty, _SCORE_TOLERANCE)
    for i in range(paths.shape[1]):
        for j in range(i):
            if cuts[j, i] >= 0:
                yield float(gains[j, i]), int(cuts[j, i]), j, i


def _moves(grid, panel, messages, history):
    """Propose whole paths from individual bins and suffix exchanges.

    One edit can alter the continuity of two edges. The complete score
    will account for simultaneous changes without summing shared gains.
    """
    from .path_edit import changes

    paths = panel.paths
    gain = changes(grid, panel, messages=messages)
    _, penalty = _continuity(grid)
    labels = np.arange(gain.shape[2])
    for a, b in ((slice(1,None),slice(None,-1)), (slice(None,-1),slice(1,None))):
        before = paths[a] == paths[b]
        gain[a] += penalty[:,None,None] * ((labels == paths[b,:,None]).astype(float) - before[:,:,None])
    rows = gain.reshape(len(paths), -1)
    best = _nominate(rows)
    scores = rows[np.arange(len(paths)), best]
    use = np.flatnonzero(scores > _SCORE_TOLERANCE)
    if len(use):
        i, v = np.divmod(best, gain.shape[2])
        proposed = paths.copy()
        proposed[use,i[use]] = v[use]
        yield "edit", proposed, dict(bins=int(len(use)))
        if len(use)>1:
            b = int(_nominate(scores))
            proposed = paths.copy()
            proposed[b,i[b]] = v[b]
            yield "edit", proposed, dict(bins=1, start=b)

    yield from _exchanges(grid, panel, messages, history)


def _exchanges(grid, panel, messages, history):
    from .path_cycle import _rank

    _, penalty = _continuity(grid)
    paths = panel.paths
    k = paths.shape[1]
    pairs = {(i, j): (cut, i, j, gain) for gain, cut, i, j in _best_swaps(messages.swaps, paths, penalty)
             if gain >= -_SCORE_TOLERANCE}
    chosen, floor = _rank(pairs, k, -np.inf, _SCORE_TOLERANCE)
    if len(chosen) < len(pairs):
        affected = {(row, cut) for cut, i, j, gain in pairs.values()
                    if len(chosen) < k and abs(gain-floor) <= _SCORE_TOLERANCE for row in (i, j)}
        history.append(dict(operation="proposals", examined=len(chosen), omitted=len(pairs)-len(chosen),
                            affected=tuple(sorted(affected))))
    for cut, i, j, delta in chosen:
        yield "suffix", _relabel(paths, cut, i, j), dict(cut=cut, rows=(i, j), proposed_gain=delta)


def _joint(grid, panel, messages, history):
    """Retain scored co-winners and identify unresolved cut correspondences."""
    from .path_cycle import cycles

    scan = cycles(grid, panel, messages=messages)
    if scan.ranked or scan.omitted:
        history.append(dict(operation="rotations", omitted=scan.omitted, tied=scan.tied,
                            affected=scan.affected))
    for cut, edges, gain in scan.ranked:
        rows, source = zip(*edges)
        proposed = panel.paths.copy()
        proposed[cut:,rows] = panel.paths[cut:,source]
        yield "rotation", proposed, dict(cut=cut, rows=rows, proposed_gain=gain)


def _fixed_gain(grid, panel, paths, base, messages=None):
    """Compare complete proposals at the same incumbent frequencies."""
    reference = None if messages is None else (panel.paths, messages)
    scores = path_sum.score(*grid.args(paths, panel.frequency), map_work=grid.map_work,
                            reference=reference, basis=grid.basis)
    return fsum(scores-panel.log_likelihood) + _path_prior(grid, paths) - base


def _marked_cuts(mask):
    """Distinct (row, first right bin) in row order in O(K B) per sweep.

    Sorting a chromosome of marks at each level would add a second
    length logarithm. Skip index expansion for the empty mask.
    """
    if not mask.any():
        return ()
    rows, cuts = np.nonzero(mask)
    return tuple(zip(rows.tolist(), cuts.tolist()))


def _span_cuts(paths, span, rows):
    """Scope an untested replacement to its named rows and adjoining cuts."""
    a, b = span
    return ((i, j) for i in rows for j in range(max(1, a), min(len(paths), b+1)))


def _challenge(grid, panel, proposals, history, rivals, visited, messages, skipped=None):
    """Compare a complete class of fixed-gain nominations before moving."""
    from .path_cycle import _rank

    base = _path_prior(grid, panel.paths)
    candidates = {}
    for action, paths, details in proposals:
        key = _signature(paths)
        if key in visited:
            if skipped is not None:
                skipped.add(key)
            continue
        # Frequencies are still in incumbent order. Charge a proposal
        # only once, at the best assignment to those frequencies.
        gain = _fixed_gain(grid, panel, paths, base, messages)
        if key not in candidates or gain > candidates[key][-1] + _SCORE_TOLERANCE:
            candidates[key] = key, paths, action, details, gain

    # The allowance covers K swaps, K rotations, two edits and one
    # tract. Additional tracts spend the same slots. Never split a tie.
    room = 1 + 2*len(panel.frequency) + 3 - len(visited)
    ranked, floor = _rank(candidates, room, -np.inf, _SCORE_TOLERANCE)
    improved = []
    peak = -np.inf
    for key, paths, action, details, gain in ranked:
        if gain < peak - _SCORE_TOLERANCE:
            if improved:
                break  # Lower classes would start from stale flanks.
            peak = gain
        peak = max(peak, gain)
        visited.add(key)
        trial = fit(grid, paths)
        event = _record(trial, action, False, fixed_gain=gain, **details)
        history.append(event)
        if trial.score > panel.score + _SCORE_TOLERANCE:
            improved.append((len(rivals), event, trial.score))
        rivals.append(trial)

    if improved:
        # Nominate one best representative and preserve co-winners
        # for the identity comparison, including their actual scores.
        i, event, _ = improved[_nominate(np.array([v[-1] for v in improved]))]
        event["accepted"] = True
        rivals[i], panel = panel, rivals[i]
    elif len(ranked) < len(candidates):
        affected = np.zeros(panel.paths.T.shape, bool)
        for _, paths, action, details, gain in candidates.values():
            if abs(gain-floor) > _SCORE_TOLERANCE:
                continue
            if "cut" in details:
                affected[details["rows"], details["cut"]] = True
            elif "child_span" in details or action == "tract":
                span = details["child_span"] if "child_span" in details else (details["start"], details["stop"])
                for row, cut in _span_cuts(panel.paths, span, details["rows"]):
                    affected[row, cut] = True
            else:
                # Each altered physical bin disputes both adjoining
                # connections, even in a multi-bin or two-tract edit.
                changed = (paths != panel.paths).T
                affected[:, 1:] |= changed[:, 1:] | changed[:, :-1]
        history.append(dict(operation="stop", reason="distinct refit limit",
                            omitted=len(candidates)-len(ranked), affected=_marked_cuts(affected)))
        return None
    return panel


@dataclass
class Sweep:
    """Search state. A cap on accepted changes is not local convergence."""

    improving: bool = False
    reusable: int | None = None


def polish(grid, panel, history, rivals, *, fixed_labels=False, progress=None):
    """Use the same stationary chromosome likelihood for all proposals.

    Reach a local optimum, then challenge it with joint permutations.
    O(K) distinct full refits in total, retaining O(B K²) words.
    Ranking at fixed frequencies can use O(log K) rounds. A stop
    never certifies absence of another arrangement.
    """
    from .path_tract import moves as tract

    from .path_coarse import moves as earlier

    def coarse(grid, panel, messages, history):
        return earlier(grid, panel, messages, history, grid.archive)

    repair = (coarse,) if grid.archive or grid.families else ()
    operators = (_exchanges, _joint) if fixed_labels else (_moves, *repair, tract, _joint)
    return _polish(grid, panel, history, rivals, operators, swaps=True, progress=progress)


def _polish(grid, panel, history, rivals, operators, *, swaps=False, progress=None):
    """Price distinct changes with one likelihood and one fixed-width allowance.

    Local moves need fitted flanks and suffix gains. Whole-path proposals
    supply their own flanks and can be priced directly on the entire grid.
    """
    visited = {_signature(panel.paths)}
    for _ in range(1 + len(panel.frequency).bit_length()):
        messages = grid.messages(panel, flanks=True, swaps=True) if swaps else None
        start = len(history)
        # A new visit to these same paths would start with a fresh
        # allowance. It could revisit an opponent ruled out earlier
        # under different frequencies. Track just this obstruction.
        if progress is not None:
            previous = visited - {_signature(panel.paths)}
        skipped = set() if progress is not None else None
        for propose in operators:
            proposals = propose(grid, panel, messages, history)
            choice = _challenge(grid, panel, proposals, history, rivals, visited, messages, skipped)
            if choice is not panel:
                break
        if choice is None or choice is panel:
            if choice is panel and progress is not None and previous.isdisjoint(skipped):
                progress.reusable = omissions(history[start:])
            # Only this final sweep speaks about these rows. Earlier
            # nominations can refer to paths which no longer exist.
            affected = tuple(pair for event in history[start:] for pair in event.get("affected", ()))
            return replace(panel, untested=affected) if affected else panel
        panel = choice
        del messages
    if progress is not None:
        progress.improving = True
    history.append(dict(operation="stop", reason="proposal limit"))
    return panel


def _unique(grid, trial, history):
    """Coalesce indistinguishable paths and retain the selected score."""
    distinct, remap = np.unique(trial.paths, axis=1, return_inverse=True)
    if distinct.shape[1] == trial.paths.shape[1]:
        return trial
    merged = fit(grid, distinct)
    history.append(_record(merged, "coalesce", True))
    return replace(merged, untested=tuple((int(remap[i]),cut) for i,cut in trial.untested))


def _limits(events):
    """Each skipped proposal or stop belongs to the innermost search.

    A parent event includes its edits' subtotal. A directed sweep uses
    the same field for an integer edit count. Hierarchy batches describe
    separate fits and never enter the terminal event traversal.
    """
    for row in events:
        edits = row.get("edits")
        if isinstance(edits, list):
            yield from _limits(edits)
        elif row["operation"] == "stop" or row.get("omitted"):
            yield row


def _work(events):
    """A stop can leave several proposals untested. Report both quantities."""
    skipped, stopped = Counter(), Counter()
    for row in _limits(events):
        if number := row.get("omitted"):
            skipped[row["operation"]] += number
        if row["operation"] == "stop":
            stopped[row["reason"]] += 1
    return dict(omissions=skipped.total()+stopped.total(),
                skipped_by_operation=dict(skipped), stops_by_reason=dict(stopped))


def omissions(events):
    """Count skipped nominations and incomplete searches, including repeated attempts."""
    return _work(events)["omissions"]


def diagnostics(panel, events):
    """Separate the selected fit and its outstanding links from search effort."""
    # A competing start can have an internal count tie. Only the
    # comparisons at the current scope can challenge this choice.
    ambiguous = any(e.get("count_ambiguous", False) or
                    (e["operation"] == "private support" and bool(e["opposed_rows"])) or
                    (e.get("count_margin") is not None and abs(e["count_margin"]) <= _SCORE_TOLERANCE)
                    for e in events)
    return dict(**panel.frequency_trace(), count_ambiguous=ambiguous,
                untested_row_cuts=len(set(panel.untested)), **_work(events))


def _counts(grid, panel, blocks, data, gaps, history, rivals):
    """Challenge a stable deletion by changing which row is omitted.

    A direct deletion costs quadratic work in the current width. Only
    when it would stop the descent, try the coherent whole-panel
    projection, including its full private-sequence comparison. Charge
    cubic work at that width against one O(K³ log K) search allowance.
    Keep the last accepted predecessor for the final fixed-width search.
    """
    from .path_novelty import novelty
    from .path_projection import project

    def deletion(upper):
        evidence = novelty(data, blocks, grid, upper, gaps)
        drop = int(_nominate(_private_prices(grid, upper.paths)-evidence.contrast))
        trial = fit(grid, np.delete(upper.paths, drop, axis=1))
        gap, private = _separation(grid, blocks, data, gaps, upper, trial, evidence)
        return evidence, drop, trial, gap, private

    def add_starts(options, projected):
        # A hierarchical start can only supply as many distinct rows
        # as the largest local dictionary. The projection has no such limit.
        k = projected.shape[1]
        proposals = [projected]
        if k <= grid.rows.max():
            proposals.append(seed(grid, k))
        for paths in proposals:
            key = _signature(paths)
            if key not in options:
                options[key] = fit(grid, paths)

    root = len(panel.frequency)
    remaining = root**3 * root.bit_length()
    previous = None
    finalists = {_signature(panel.paths): panel}
    while len(panel.frequency) > 1:
        k = len(panel.frequency)
        check, weakest, direct, margin, contrast = deletion(panel)
        trial, initial = direct, margin
        options = {_signature(direct.paths): direct}
        before = panel
        projected = None
        if margin >= -_SCORE_TOLERANCE:
            if remaining < k**3:
                history.append(dict(operation="count proposals", count=k, omitted=1))
            else:
                remaining -= k**3
                projected, arranged = project(grid, panel)
                key = _signature(arranged)
                if key != _signature(panel.paths):
                    if key not in finalists:
                        finalists[key] = fit(grid, arranged)
                    other = finalists[key]
                    improve = _roster_score(grid, other) > _roster_score(grid, panel) + _SCORE_TOLERANCE
                    history.append(_record(other, "rethread", improve))
                    rivals.append(panel if improve else other)
                    if improve:
                        panel = other
                        check, weakest, direct, margin, contrast = deletion(panel)
                        trial, initial = direct, margin
                        options = {_signature(direct.paths): direct}

                # A changed upper panel has its own weakest named word.
                # Do not let a different projection conceal its rejection.
                add_starts(options, projected)
                if initial >= -_SCORE_TOLERANCE:
                    choices = list(options.values())
                    values = np.array([_roster_score(grid, p) for p in choices])
                    trial = choices[_nominate(values)]
                    if trial is not direct:
                        margin, contrast = _separation(grid, blocks, data, gaps, panel, trial, check)

        accepted = margin < -_SCORE_TOLERANCE
        history.append(_record(trial, "count", accepted, gain=panel.score-trial.score,
                               dropped=weakest, direct=direct.score, direct_margin=initial,
                               **_count_evidence(panel, trial, margin, contrast,
                                                gain=_roster_score(grid, panel)-_roster_score(grid, trial))))
        rivals.append(panel if accepted else trial)
        if not accepted:
            break
        # If the selected upper arrangement changed, its own projection
        # can differ from the one just tried. Otherwise retain that work.
        previous = panel if projected is None or panel is not before else None
        panel, finalists = trial, options

    if previous is not None:
        add_starts(finalists, project(grid, previous)[0])
    return panel, list(finalists.values())


def _search(grid, start, blocks, data, gaps, events, polished):
    """Nominate counts at both ends of an unfinished linkage sweep.

    Deleting a row and repairing a junction need not commute. When the
    first sweep uses its last move, let its continuation also propose
    a width. Both points enter the same count search. Reuse a completed
    sweep when the width comparison leaves its input unchanged.
    """
    events.append(_record(start, "initial", True))
    edits, rivals = [], []
    state = Sweep()
    first = polish(grid, start, edits, rivals, progress=state)
    prepared = _unique(grid, first, edits)
    events.append(_record(prepared, "initial refinement", True, initial=start.score,
                          edits=edits, omitted=omissions(edits)))

    known = (first, ()) if state.reusable is not None else None
    continuation = []
    if state.improving:
        more, opponents = [], []
        advanced = polish(grid, first, more, opponents)
        other = _unique(grid, advanced, more)
        if _signature(other.paths) != _signature(prepared.paths):
            known = advanced, opponents
            reuse = (advanced, ()) if other is advanced else None
            continuation.append((other, more, opponents, reuse))
        else:
            known = advanced, ()
            rivals.extend(opponents)

    primary = prepared, events, rivals, known if prepared is first else None
    for current, trace, others, reused in (primary, *continuation):
        trial = _refine_width(grid, start, current, blocks, data, gaps, trace, others, polished, reused)
        yield trial, trace, others
    if state.improving:
        events.append(dict(operation="continued linkage", count=len(advanced.frequency),
                           score=advanced.score, initial=first.score, edits=more, omitted=omissions(more)))


def _refine_width(grid, start, prepared, blocks, data, gaps, events, rivals, polished, reused):
    panel, finalists = _counts(grid, prepared, blocks, data, gaps, events, rivals)
    # An unrefined arrangement can conceal a better connection. Compare
    # the distinct starts at the selected width after the same search.
    # A narrower subset of the incoming mesh can preserve intact
    # words lost by early edits or deletions. Only the ordered mesh
    # nominates it, leaving the independent carrier start untouched.
    prefix = None
    k = len(panel.frequency)
    if k <= start.prefix_limit:
        words = np.ascontiguousarray(start.paths[:, :k])
        key = _signature(words)
        if all(_signature(other.paths) != key for other in finalists):
            prefix = fit(grid, words)
            finalists.append(prefix)
    if panel is prepared and reused is not None:
        winner, previous = reused
        rivals.extend(previous)
    else:
        winner = polish(grid, panel, events, rivals)
    for candidate in finalists:
        if candidate is panel:
            continue
        edits = []
        trial = polish(grid, candidate, edits, rivals)
        improve = trial.score > winner.score + _SCORE_TOLERANCE
        events.append(_record(trial, "refinement", improve, initial=candidate.score, prefix=candidate is prefix,
                              edits=edits, omitted=omissions(edits)))
        if _signature(trial.paths) != _signature(winner.paths):
            other = winner if improve else trial
            rivals.append(other)
            polished.setdefault(_signature(other.paths), other)
        if improve:
            winner = trial
    winner = _unique(grid, winner, events)
    polished.pop(_signature(winner.paths), None)
    return winner


def _attach(grid, panel, scan, history, rivals):
    """Replace one end, preserving K. Fit every retained candidate at the same start."""
    trials = []
    for cut, i, j, side, gain in scan.endpoints:
        paths = panel.paths.copy()
        span = slice(cut, None) if side else slice(cut)
        paths[span, i] = panel.paths[span, j]
        trial = fit(grid, paths)
        event = _record(trial, "reattach", False, gain=trial.score-panel.score, proposed_gain=gain,
                        cut=cut, rows=(i, j), side=side)
        history.append(event)
        trials.append((trial, event))
    peak = max((p.score for p, _ in trials), default=-np.inf)
    best = [(p, e) for p, e in trials if peak-p.score <= _SCORE_TOLERANCE]
    winner = panel
    if peak > panel.score + _SCORE_TOLERANCE:
        winner, event = best[0]
        event["accepted"] = True
        rivals.append(panel)
    rivals.extend(p for p, _ in trials if p is not winner)
    if winner is not panel and len(best) > 1:
        winner = replace(winner, admitted=tuple(p.paths for p, _ in best[1:]))
    return winner


def _extend(grid, blocks, data, gaps, panel, history, rivals, room, work=None):
    """Challenge each accepted splice again under the same origin and count law.

    Each pass gets half the remaining nomination width. For K incoming
    paths this permits fewer than 2K complete reattachments and 2K
    splits over O(log K) scans. Fitting all stored rivals costs O(BK²)
    path space. An exhausted search never certifies a fixed point.
    """
    from .path_split import split_moves
    from .path_resolution import _Work

    if work is None:
        work = _Work.for_join(len(grid.rows), len(panel.frequency)+int(grid.rows.max()), len(gaps)+1)

    def nominate(current, next_limit=0):
        return split_moves(grid, current, messages=grid.messages(current, flanks=True),
                           limit=limit, next_limit=next_limit)

    limit = len(panel.frequency)
    scan, fitted = None, {}
    while limit:
        if scan is None:
            scan = nominate(panel)
        if scan.ends_omitted:
            history.append(dict(operation="proposals", examined=len(scan.endpoints), omitted=scan.ends_omitted,
                                affected=scan.affected))
        candidate = _attach(grid, panel, scan, history, rivals)
        if candidate is not panel:
            # This panel also starts the next round if no split wins.
            fitted.clear()
            scan = nominate(candidate, limit//2)
        chosen = _split(grid, blocks, data, gaps, candidate, history, rivals, room, scan, fitted, work)
        if chosen is panel:
            return panel
        if chosen is candidate:
            scan = scan.narrower
        else:
            scan = None
            fitted.clear()
        panel = chosen
        limit //= 2
    history.append(dict(operation="stop", reason="splice budget"))
    return panel


def _split_trials(grid, panel, history, rivals, room, scan, known, fitted):
    """Score each distinct whole transmission once from the same frequency start."""
    from .local import LargerPanel

    if scan.omitted or scan.tied:
        history.append(dict(operation="split proposals", omitted=scan.omitted,
                            tied=scan.tied, affected=scan.affected))
    if scan.ranked and room is not None and len(panel.frequency) >= room:
        raise LargerPanel(len(panel.frequency)+1)
    trials = []
    for cut, i, j, h, estimate in scan.ranked:
        paths = np.column_stack((panel.paths, panel.paths[:, i]))
        paths[cut:, i] = panel.paths[cut:, j]
        paths[:cut, -1] = panel.paths[:cut, h]
        key = _signature(paths)
        if key in known:
            continue
        known.add(key)
        # Same ordered parent, same splice and same uniform frequency start.
        # Each recorded rival still needs its own identity on promotion.
        splice = cut, i, j, h
        if splice in fitted:
            trial = replace(fitted[splice])
        else:
            trial = fit(grid, paths)
            fitted[splice] = trial
        event = _record(trial, "split", False, gain=trial.score-panel.score,
                        proposed_gain=estimate, cut=cut, rows=(i,j,h))
        history.append(event)
        rivals.append(trial)
        trials.append((trial, event))
    return trials


def _admit(grid, blocks, data, gaps, panel, trials, history):
    """Best supported membership at one proposed count.

    A higher scoring inherited word can hide a different, private
    founder. Optimize phase within each multiset of local copies.
    Compare the distinct memberships in whole-score order until no
    remaining one can beat a supported proposal. Retain the full
    transmission alternatives even when their count is rejected.
    """
    base = _roster_score(grid, panel)
    choices = {}
    for trial, event in trials:
        key = _signature(trial.paths)
        if len(set(key)) != len(key) or key in choices:
            continue
        choices[key] = _roster_score(grid, trial), trial, event
    # First fit the linkage of each proposed multiset. Test every phase
    # tied for its best price. A worse linkage can manufacture apparent
    # private words by splicing the very same copies differently.
    leaders = {}
    best = []
    peak = base
    for value, trial, event in sorted(choices.values(), key=lambda t: -t[0]):
        if peak-value > _SCORE_TOLERANCE:
            break
        membership = np.sort(trial.paths, axis=1).tobytes()
        if leaders.setdefault(membership, value)-value > _SCORE_TOLERANCE:
            continue
        margin, private = _separation(grid, blocks, data, gaps, trial, panel)
        event.update(_count_evidence(trial, panel, margin, private, gain=value-base))
        if margin > _SCORE_TOLERANCE:
            best.append((trial, event))
            peak = max(peak, value)
    if not best:
        return None
    candidate, event = best[0]
    if len(best) > 1:
        history.append(dict(operation="phase tie", count=len(candidate.frequency), tied=len(best)))
    return replace(candidate, admitted=tuple(p.paths for p, _ in best[1:])), event


def _split(grid, blocks, data, gaps, panel, history, rivals, room, scan, fitted, work):
    """Only a supported new independent founder can increase the count."""
    from . import path_resolution

    known = set()
    trials = _split_trials(grid, panel, history, rivals, room, scan, known, fitted)
    polished = path_resolution.repair(grid, panel, work, history, trials)
    for trial in list(polished):
        key = _signature(trial.paths)
        if len(key) != len(panel.frequency)+1 or key in known:
            continue
        known.add(key)
        event = _record(trial, "split", False, gain=trial.score-panel.score, repaired=True)
        history.append(event)
        rivals.append(trial)
        trials.append((trial, event))
    choice = _admit(grid, blocks, data, gaps, panel, trials, history)
    if choice is None:
        return panel
    winner, decision = choice
    decision["accepted"] = True
    rivals[:] = [t for t in rivals if t.paths is not winner.paths]
    rivals.append(panel)
    return winner


def _nearby(panel, polished, history):
    """Nominate opponents that can share a split with this arrangement.

    Reversing a split replaces two of K+1 transmitted words by one
    joined word. Two such joins leave at least K+1−4 common words.
    Keep whole score ties together. This bounds which starts we expand,
    not the score attainable after several subsequent moves.
    """
    current = _signature(panel.paths)
    words = set(current)
    candidates = [(key, p) for key, p in polished.items() if len(key) == len(current) and key != current]
    close = [panel.score, *(p.score for key, p in candidates if len(words.difference(key)) <= 3)]
    selected = [p for _, p in candidates if any(abs(p.score-s) <= _SCORE_TOLERANCE for s in close)]
    if len(selected) < len(candidates):
        history.append(dict(operation="split starts", examined=len(selected),
                            omitted=len(candidates)-len(selected)))
    return selected


def _transmissions(grid, panel, polished, history, rivals, room):
    """A losing K arrangement can expose a better shared transmission.

    One scan per nominated polished opponent at the selected count.
    The earlier count contest stands. Only the common origin comparison
    can assign these K+1 transmissions to the K biological founders.
    """
    from .path_split import split_moves

    k = len(panel.frequency)
    known = {_signature(q.paths) for q in rivals if len(q.frequency) == k+1}
    for other in _nearby(panel, polished, history):
        scan = split_moves(grid, other, messages=grid.messages(other, flanks=True))
        events = []
        added = len(_split_trials(grid, other, events, rivals, room, scan, known, {}))
        if events:
            history.append(dict(operation="transmission proposals", count=k, added=added,
                                initial=other.score, edits=events, omitted=omissions(events)))


def _finalists(grid, blocks, data, gaps, panel, history, rivals):
    """Revisit the stronger memberships at a count on the same lower evidence.

    Deleting and regrowing a row can leave a better panel of the same
    width in the history. The alternative needs its own private-sequence
    evidence. Compare it to the strongest stored smaller panel or its
    coherent projection, whichever fits better. Keep unresolved ties
    in the identity comparison. Project the leader once and use the
    same lower benchmark for all stronger candidates.
    """
    from .path_projection import project

    k = len(panel.frequency)
    same = [i for i, r in enumerate(rivals) if len(r.frequency) == k]
    if k == 1 or not same:
        return panel
    prices = {i: _roster_score(grid, rivals[i]) for i in same}
    index = max(same, key=prices.get)
    best = rivals[index]
    base = _roster_score(grid, panel)
    if prices[index] <= base + _SCORE_TOLERANCE:
        return panel
    lower = [r for r in rivals if len(r.frequency) == k-1]
    projected, _ = project(grid, best)
    key = _signature(projected)
    if not any(_signature(r.paths) == key for r in lower):
        lower.append(fit(grid, projected))
        rivals.append(lower[-1])
    other = max(lower, key=lambda r: _roster_score(grid, r))
    trials = [(rivals[i], {}) for i in same if prices[i] > base + _SCORE_TOLERANCE]
    choice = _admit(grid, blocks, data, gaps, other, trials, history)
    if choice is None:
        evidence = next((e for p, e in trials if p is best), {})
        history.append(_record(best, "contest", False, gain=best.score-panel.score,
                               lower=other.score, **evidence))
        return panel
    winner, evidence = choice
    history.append(_record(winner, "contest", True, gain=winner.score-panel.score,
                           lower=other.score, **evidence))
    rivals[:] = [p for p in rivals if p.paths is not winner.paths]
    rivals.append(panel)
    return winner


def _origin_score(whole, refunds, contrast):
    """Weigh all possible inherited mosaics against independent origins.

    Each omission has odds exp(-D_h). The weights after including the
    intact possibility in the denominator sum to at most one, so
    whole + max(refunds) bounds the score even for negative refunds.
    The contrasts are conditional composite evidence.
    """
    shift = min(0., float(contrast.min()))
    odds = shift-contrast
    inherited = np.logaddexp.reduce(odds+refunds)
    total = np.logaddexp(shift, np.logaddexp.reduce(odds))
    return float(whole + (inherited-total))


def _interior(grid, panel, history):
    """Nominate the top fixed-frequency class of shared tracts."""
    from .path_tract import interiors

    base = _path_prior(grid, panel.paths)
    candidates = []
    for paths, info in interiors(grid, panel.paths, history):
        gain = _fixed_gain(grid, panel, paths, base)
        if gain > _SCORE_TOLERANCE:
            candidates.append((gain, paths, info))
    if not candidates:
        return ()
    peak = max(gain for gain, _, _ in candidates)
    top = [(paths, info) for gain, paths, info in candidates if peak-gain <= _SCORE_TOLERANCE]
    # The generator supplies at most one nomination per row. Fit the
    # entire leading class so the common origin score can separate it.
    return [(fit(grid, paths), dict(info, proposed_gain=peak)) for paths, info in top]


def _origins(grid, blocks, data, gaps, panel, history, rivals):
    """Profile all competing transmissions at one biological count.

    A split or a reattachment can introduce an arrangement that needs
    refinement with all carriers present. Give stationary co-winners
    the same origin comparison. Prices here are relative to the label
    adjustment for this proposed biological panel.
    """
    from .path_novelty import origin_contrasts

    m = len(panel.frequency) + 1
    base = _shared_labels(grid, panel.paths)[0]

    def omission_prior(paths):
        sharing = _shared_labels(grid, paths)[1:] - base
        return _omission_refunds(grid, paths, sharing), sharing

    # Key by complete unordered set. The same paths can arrive more
    # than once. No observation gains weight from a second nomination.
    original = _signature(panel.paths)
    scored = {original: (panel.score, panel, None, None, None)}
    best = panel.score

    def compete(trial, prior=None, index=None):
        nonlocal best
        key = _signature(trial.paths)
        if len(set(key)) != len(trial.frequency):
            return None
        contrast = None
        if len(key) == m:
            if prior is None:
                prior = omission_prior(trial.paths)
            contrast = origin_contrasts(data, blocks, grid, trial, gaps)
            score = _origin_score(trial.score, prior[0], contrast)
            if index is None:
                index = len(rivals)
                rivals.append(trial)
        else:
            score = _roster_score(grid, trial) - base
        if key not in scored or score > scored[key][0] + _SCORE_TOLERANCE:
            scored[key] = score, trial, index, prior, contrast
        best = max(best, score)
        return score

    def leaders():
        from .path_identity import same_transmission

        # Preserve every competing explanation, but do not give an
        # alternative name for the same transmission a second vote.
        first, *rest = [row for row in scored.values() if best-row[0] <= _SCORE_TOLERANCE]
        paths = first[1].paths
        return [first, *(t for t in rest if not same_transmission(blocks, grid, paths, t[1].paths))]

    offers = {}
    for i, trial in enumerate(rivals):
        if len(trial.frequency) == m:
            key = _signature(trial.paths)
            if len(set(key)) == m and (key not in offers or trial.score > rivals[offers[key]].score):
                offers[key] = i

    # Reuse the full omission terms for the bound and the scored offer.
    bounds = []
    for i in offers.values():
        trial = rivals[i]
        prior = omission_prior(trial.paths)
        bounds.append((trial.score + prior[0].max(), i, prior))
    for bound, i, prior in sorted(bounds, key=lambda t: -t[0]):
        if bound < best - _SCORE_TOLERANCE:
            break
        compete(rivals[i], prior, i)

    def refine(grid, panel, history):
        edits, alternatives = [], []
        # The K founder panel has already passed the content and count
        # comparison. Challenge linkage without rewriting its local words.
        # A provisional transmission has no such fit before projection.
        trial = polish(grid, panel, edits, alternatives, fixed_labels=len(panel.frequency) < m)
        if edits:
            history.append(dict(operation="transmission search", edits=edits, omitted=omissions(edits)))
        return [(q, {}) for q in (trial, *alternatives) if trial.score-q.score <= _SCORE_TOLERANCE]

    # Do not choose a preferred history to repair when the signed
    # evidence tied at the preceding contest. Every eligible phase has
    # already paid its sharing adjustment and can challenge identity.
    for i, price in panel.prices or ():
        other = rivals[i]
        key = _signature(other.paths)
        if best-price <= _SCORE_TOLERANCE and key not in scored:
            scored[key] = price, other, None, None, None

    for operation, propose in (("shared interval", _interior), ("transmission", refine)):
        leading = leaders()
        if len(leading) > 1:
            break
        price, source, i, prior, contrast = leading[0]
        start = best
        batch = []
        for trial, details in propose(grid, source, history):
            if trial.paths is source.paths:
                # An unchanged sweep can still discover untested cuts.
                scored[_signature(source.paths)] = price, trial, i, prior, contrast
                continue
            value = compete(trial)
            if value is not None:
                batch.append((trial, value, details))
        for trial, value, details in batch:
            accepted = value-start > _SCORE_TOLERANCE and best-value <= _SCORE_TOLERANCE
            shown = replace(trial, score=value) if len(trial.frequency) < m else trial
            history.append(_record(shown, operation, accepted, gain=value-start, adjusted=value, **details))

    intact = [(value, other) for value, other, index, _, _ in scored.values() if index is None]
    return leaders(), intact


def _ownership(grid, blocks, data, gaps, panel, history, rivals, *, lower=None):
    """Compare origins before assigning the surviving founders.

    A reduction competes against the full explanation of the current
    count, including its best inherited word. Put both profiles on
    the same scale by restoring the label adjustment each removed.
    """
    incumbent_prices = panel.comparisons(rivals)
    leading, intact = _origins(grid, blocks, data, gaps, panel, history, rivals)
    if lower is not None:
        # The current founders can also be a transmission of the smaller set.
        if not any(p.paths is panel.paths for p in rivals):
            rivals.append(panel)
        lower = replace(lower, prices=())
        alternatives, smaller = _origins(grid, blocks, data, gaps, lower, history, rivals)
        current = leading[0][0] + _shared_labels(grid, panel.paths)[0]
        reduced = alternatives[0][0] + _shared_labels(grid, lower.paths)[0]
        delta = reduced-current
        accepted = delta > _SCORE_TOLERANCE
        history.append(_record(lower, "origin comparison", accepted, gain=delta,
                               profiles=(current, reduced), count_ambiguous=abs(delta) <= _SCORE_TOLERANCE))
        if accepted:
            panel = lower
            incumbent_prices = {}
            leading, intact = alternatives, smaller
        else:
            rivals.append(lower)

    (best, source, index, prior, contrast), *ties = leading
    original = _signature(panel.paths)
    m = len(panel.frequency) + 1

    def omission_support(prior, evidence):
        # Conditional on an inherited word, the same terms as in
        # _origin_score give the relative support for each omission.
        refunds, _ = prior
        support = refunds - evidence
        peak = float(support.max())
        return support, peak, np.flatnonzero(peak - support <= _SCORE_TOLERANCE).tolist()

    def projected(winner):
        tied = []
        classes = [t for t in ties if t[2] is not None]
        if classes:
            words = set(_signature(winner.paths))
            # Every tied class must uniquely support the displayed owners.
            # Check its stored contrasts without refitting any subsets.
            for score, other, j, prior, evidence in classes:
                _, _, top = omission_support(prior, evidence)
                if len(top) != 1 or words != {
                    row.tobytes() for i, row in enumerate(other.paths.T) if i != top[0]
                }:
                    tied.append((j, best-score, tuple(top)))
            history.append(dict(operation="origin tie", alternatives=[t[2] for t in classes],
                                omitted=m*len(classes), score=best))
        return replace(winner, score=best, tied_origins=tuple(tied))

    if index is None:
        prices = incumbent_prices if _signature(source.paths) == original else {}
        for price, other in intact:
            if other is not source:
                prices[len(rivals)] = price
                rivals.append(other)
        return replace(projected(source), prices=tuple(prices.items()))

    # All K-subsets explain the same emitted likelihood. Only their
    # differences in biological support enter the within-set comparison.
    choices = []
    for h in range(m):
        paths = np.delete(source.paths, h, axis=1)
        choices.append(panel if _signature(paths) == original else fit(grid, paths))
    biological = [t.score for t in choices]
    support, peak, equal = omission_support(prior, contrast)
    drop = next((h for h in equal if choices[h] is panel), equal[0])
    # The winning roster represents the full class score. Other members
    # retain exactly their within-class likelihood gaps, including ties.
    selected = projected(choices[drop])
    if source.untested:
        # Reusing the incoming K fit can permute surviving words.
        # Match each whole word once, even if all its cuts are disputed.
        labels = {row.tobytes(): i for i, row in enumerate(selected.paths.T)}
        dest = {i: labels[row.tobytes()] for i, row in enumerate(source.paths.T) if i != drop}
        affected = np.zeros(selected.paths.T.shape, bool)
        for i, b in selected.untested:
            affected[i, b] = True
        for i, b in source.untested:
            if i != drop:
                affected[dest[i], b] = True
        selected = replace(selected, untested=_marked_cuts(affected))
    alternatives = [replace(p, score=float(best + (support[h] - peak)))
                    for h, p in enumerate(choices) if h != drop]
    refunds, sharing = prior
    event = _record(selected, "origin", True, changed=choices[drop] is not panel,
                    transmitted=index, omitted_row=drop, tied_rows=equal,
                    biological_scores=biological, sharing_log_ratios=sharing.tolist(),
                    omission_refunds=refunds.tolist(),
                    derived_contrasts=contrast.tolist(), conditional_support=support.tolist(),
                    gain=best-panel.score)
    history.append(event)
    # One representative of tied origins cannot decide their phase.
    unresolved = len(equal) > 1 or bool(selected.tied_origins)
    if unresolved:
        if not any(p is panel for p in choices):
            alternatives.append(panel)
    elif choices[drop] is not panel:
        from .path_profile import Unpriced, assignments

        detail = []
        try:
            scores = assignments(grid, blocks, data, gaps, source, (panel, selected), drop, detail)
        except Unpriced as exc:
            # Keep the proposed projection and its unpriced opponent
            # distinct. Neither receives a made-up comparison margin.
            event.update(omitted=1, donor_renderings_at_least=exc.args[0])
            rivals.append(panel)
            first = len(rivals)
            rivals.extend(other for other in alternatives if _signature(other.paths) != original)
            prices = tuple((i, rivals[i].score) for i in range(first, len(rivals)))
            return replace(selected, prices=prices, unpriced=(first-1,))
        event["donor_profiles"] = detail
        delta = scores[1]-scores[0]
        retain = delta < -_SCORE_TOLERANCE
        rejected = selected if retain else panel
        if retain:
            selected = replace(panel, score=best)
        # Preserve the transmission class score. Translate only gaps
        # within that class. Price the incoming arrangement once.
        alternatives = [replace(other, score=other.score + (delta if retain else 0.))
                        for other in alternatives if _signature(other.paths) != original]
        alternatives.append(replace(rejected, score=best-abs(delta)))
        event.update(assignment_scores=scores, assignment_gain=delta, changed=not retain)
    # Earlier same-width fits supplied nominations on another scale.
    # Keep their positions for the history and any tied transmissions.
    prices = tuple((i, p.score) for i, p in enumerate(alternatives, len(rivals)))
    rivals.extend(alternatives)
    return replace(selected, prices=prices)


def _private_support(grid, blocks, data, gaps, panel):
    """Challenge each displayed founder against the other displayed rows.

    A shared tract can have weak private support even with compelling
    carrier evidence. The margin alone cannot identify a lower count.
    """
    from .path_novelty import novelty

    k = len(panel.frequency)
    evidence = novelty(data, blocks, grid, panel, gaps)
    prices = _private_prices(grid, panel.paths)
    contrasts = evidence.contrast
    margins = contrasts-prices
    minimum = float(margins.min())
    return dict(operation="private support", count=k, row_costs=prices.tolist(),
                private_margin=minimum, critical_multiplier=float((contrasts/prices).min()),
                weakest_rows=np.flatnonzero(margins <= minimum+_SCORE_TOLERANCE).tolist(),
                opposed_rows=np.flatnonzero(margins < -_SCORE_TOLERANCE).tolist(),
                row_contrasts=contrasts.tolist(), max_person_fractions=evidence.concentration.tolist())


def reconstruct(grid, blocks, data, morgans, room=None, *, resume=None, checkpoint=None):
    """One adaptive hierarchy from all initial block panels to each supported chromosome."""
    from .path_hierarchy import assemble

    basis = path_sum.centered(grid.transfer, grid.offsets, grid.map_work)
    return assemble(replace(grid, basis=basis), blocks, data, morgans, room,
                    resume=resume, checkpoint=checkpoint)


@dataclass(frozen=True)
class FirstStart:
    """Completed carrier search before any joined offer or ownership comparison."""

    history: tuple
    retained: tuple
    settled: tuple
    polished: tuple
    groups: tuple


def solve(grid, blocks, data, gaps, joined, room, *, resume=None, checkpoint=None):
    """The same evidence, count search and repair on each disjoint parent span.

    Retain the proposed mesh as a complete competing arrangement.
    The carrier profile is a second nomination on this same grid.
    Growth, ownership and all comparisons use the signed observations.
    """
    from . import path_profile, path_resolution

    start = grid.initial

    def explore(offer, events):
        for candidate, trace, alternatives in _search(grid, offer, blocks, data, gaps, events, polished):
            key = _signature(candidate.paths)
            if key not in settled:
                retained.append(candidate.paths)
                capacity = len(start.frequency) + max(len(offer.frequency), len(candidate.frequency))
                current, work = path_resolution.settle(grid, candidate, trace, alternatives, capacity, len(gaps)+1)
                trial = _extend(grid, blocks, data, gaps, current, trace, alternatives, room, work)
                settled[key] = _finalists(grid, blocks, data, gaps, trial, trace, alternatives)
            groups.append(alternatives)
            rivals.extend(alternatives)

    if resume is None:
        history, rivals, retained, groups = [], [], [], []
        polished, settled = {}, {}
        explore(start, history)
        if checkpoint is not None:
            # Freeze just the completed prefix. The rest of this solve
            # can append events and opponents before a memory readmission.
            checkpoint(FirstStart(tuple(history), tuple(retained), tuple(settled.values()),
                                  tuple(polished.values()), tuple(map(tuple, groups))))
    else:
        history, retained, groups = list(resume.history), list(resume.retained), list(resume.groups)
        rivals = [p for group in groups for p in group]
        polished = {_signature(p.paths): p for p in resume.polished}
        settled = {_signature(a): p for a, p in zip(retained, resume.settled, strict=True)}

    if joined is not None and _signature(joined.paths) != _signature(start.paths):
        edits = []
        explore(joined, edits)
        history.append(dict(operation="parent search", proposed=len(joined.frequency),
                            edits=edits, omitted=omissions(edits)))
    panel = path_profile.compare(grid, blocks, data, gaps, settled.values(), history, rivals)
    _transmissions(grid, panel, polished, history, rivals, room)
    lower = path_resolution.narrower(grid, panel, history, rivals, groups)
    selected = _ownership(grid, blocks, data, gaps, panel, history, rivals, lower=lower)
    return (selected, history, rivals), retained
