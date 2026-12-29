"""Find coherent chromosome paths using the conditional ordered-pair likelihood.

Local row labels can repeat, disappear or exchange over an interval. Sample
co-occurrences suggest connections. Only a complete score compares them.
"""

from dataclasses import dataclass, replace
from functools import cached_property
from math import fsum, lgamma, log

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from . import path_sum
from .local_blocks import _TARGET_MORGANS
from .local_copy import REDRAWS_PER_MORGAN
from .read_dependence import _view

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
    parts = max(1, int(np.ceil(span / _TARGET_MORGANS - 1.e-10)))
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
    pack_scores(data, plans, transfer, map_work, pair=pair)
    return Grid(pair, offsets, rows, reset, spans, starts, mass, transfer, map_work)


@dataclass(frozen=True)
class Panel:
    """One scored arrangement. Frequencies are conditional on named draws."""

    paths: np.ndarray           # bin × named chromosome
    frequency: np.ndarray
    score: float
    log_likelihood: np.ndarray
    converged: bool
    updates: int
    untested: tuple[tuple[int, int], ...] = ()  # disputed (row, first right bin)
    tied_origins: tuple[tuple[int, float, tuple[int, ...]], ...] = ()  # rival, gap, best omissions
    sweeps: int | None = None
    terminal_converged: bool | None = None
    first_rival: int = 0      # start of comparisons priced with the final roster
    prefix_limit: int = 0     # distinct greedy admissions of an incoming mesh

    def frequency_trace(self):
        """Selected score and stopping diagnostics describe different evaluations."""
        return dict(converged=bool(self.converged), updates=self.updates,
                    sweeps=self.sweeps, terminal_converged=self.terminal_converged)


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
    """One independent word and the count prior, in nats.

    A private sequence test specifies which word is challenged, so
    there is only one slot. Undoing the prior for a whole unordered
    set instead restores the k possible placements of its extra word.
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


def _private_prices(grid, paths, sharing=None):
    """Negative log probability of each specified path given its peers, plus count cost.

    Marginalizing one draw leaves the remaining group law unchanged.
    The directional mixtures for all paths and all but one give the
    conditional log cost. A specified path has no permutation bonus.
    """
    if sharing is None:
        sharing = _shared_labels(grid, paths)
    stay, penalty = _continuity(grid)
    switches = penalty @ (paths[1:] != paths[:-1])
    return _row_charge(grid, paths.shape[1]) - stay + switches + sharing[1:] - sharing[0]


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
    positivity and ascent of the expected complete log likelihood.
    The variational panel score is different and still has to be
    measured at every visited point.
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


def fit(grid, paths, frequency=None):
    """Fit expected chromosome draws including redraws into the same path."""
    k = paths.shape[1]
    if frequency is None:
        frequency = np.full(k, 1./k)
    prior = _path_prior(grid, paths)
    # Reuse one projection for the cells not covered by the centered
    # basis. Collapsing a plateau requires the original log operators.
    capacity = len(paths)
    if grid.basis is not None and np.all(grid.reset > 0.):
        active = ~np.isfinite(grid.basis[1])
        capacity = int(np.count_nonzero(active, axis=1).max(initial=0))
        del active
    packed = path_sum.fit_cache(len(grid.transfer), capacity, k)
    best = previous = None
    for count in range(1, _FREQUENCY_UPDATES+1):
        state = path_sum.analyze(*grid.args(paths, frequency), map_work=grid.map_work,
                                 packed=packed, basis=grid.basis)
        score = _bound(state.log_likelihood, frequency, state.draws) + prior
        expected = state.draws[:-1] + .5
        update = expected / fsum(expected)
        done = np.linalg.norm(update-frequency) <= _FREQUENCY_TOLERANCE
        # The converged point is terminal, so a tie can never accumulate
        # losses across sweeps. Keep its actual likelihood and frequencies.
        if best is None or score > best.score or (done and best.score-score <= _SCORE_TOLERANCE):
            best = Panel(paths, frequency, score, state.log_likelihood, done, count)
        if done:
            break
        proposal = _frequency_step(frequency, update, previous)
        previous = frequency, update
        frequency = proposal
    return replace(best, sweeps=count, terminal_converged=bool(done))


def _profile(grid, start, stop, count):
    """Sample-specific deviations from the local carrier frequencies.

    Constant and empty samples cannot bridge gaps. This projection only
    proposes links. It discards information about which rows co-occur as
    a pair, so marginal ties must be challenged with the full likelihood.
    """
    k = grid.rows[start]
    e = grid.pair[:,grid.offsets[start]:grid.offsets[stop]].reshape(len(grid.pair),-1,k+1,k+1)
    ll = e[:,:,:k,:k].sum(axis=1)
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
    """Merge balanced carrier profiles and trace the selected rows once."""
    blocks = len(grid.spans)
    width = grid.rows.max()
    if count is not None:
        width = min(count, width)
    paths = np.empty((len(grid.rows), width), np.int64)
    # Every interior boundary is the midpoint of exactly one merge.
    links = np.empty((blocks-1, width, 2), np.int64)

    def merge(first, stop):
        if stop-first == 1:
            a, b = grid.spans[first]
            rows, profile = _profile(grid, a, b, width)
            paths[a, :len(rows)] = rows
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
    # Each link covers its wider child. Propagate only the final slots
    # and gather each dictionary from the first row of its own span.
    stack = [(0, blocks, np.arange(width))]
    while stack:
        first, stop, slots = stack.pop()
        if stop-first == 1:
            a, b = grid.spans[first]
            paths[a:b] = paths[a, slots]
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

    # Allow one full round of K swaps, K rotations, two edits and a
    # tract. Later rounds share what remains. Never split a tie.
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
        trial = fit(grid, paths, panel.frequency)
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
        affected = {(i, d["cut"]) for _, _, _, d, gain in candidates.values()
                    if "cut" in d and abs(gain-floor) <= _SCORE_TOLERANCE for i in d["rows"]}
        history.append(dict(operation="stop", reason="distinct refit limit",
                            omitted=len(candidates)-len(ranked), affected=tuple(sorted(affected))))
        return None
    return panel


def polish(grid, panel, history, rivals, *, fixed_labels=False, settled=None):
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

    repair = (coarse,) if grid.archive else ()
    operators = (_exchanges, _joint) if fixed_labels else (_moves, *repair, tract, _joint)
    return _polish(grid, panel, history, rivals, operators, swaps=True, settled=settled)


def _polish(grid, panel, history, rivals, operators, *, swaps=False, settled=None):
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
        if settled is not None:
            previous = visited - {_signature(panel.paths)}
        skipped = set() if settled is not None else None
        for propose in operators:
            proposals = propose(grid, panel, messages, history)
            choice = _challenge(grid, panel, proposals, history, rivals, visited, messages, skipped)
            if choice is not panel:
                break
        if choice is None or choice is panel:
            if choice is panel and settled is not None and previous.isdisjoint(skipped):
                settled.append(omissions(history[start:]))
            # Only this final sweep speaks about these rows. Earlier
            # nominations can refer to paths which no longer exist.
            affected = tuple(pair for event in history[start:] for pair in event.get("affected", ()))
            return replace(panel, untested=affected) if affected else panel
        panel = choice
        del messages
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


def omissions(events):
    """Number of untested nominations and uncompleted searches."""
    return sum((row["operation"] == "stop") + row.get("omitted", 0) for row in events)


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
        return evidence, drop, trial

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
        check, weakest, direct = deletion(panel)
        margin, contrast = _separation(grid, blocks, data, gaps, panel, direct, check)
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
                    improve = other.score > panel.score + _SCORE_TOLERANCE
                    history.append(_record(other, "rethread", improve))
                    rivals.append(panel if improve else other)
                    if improve:
                        panel = other
                        check, weakest, direct = deletion(panel)
                        options = {_signature(direct.paths): direct}

                add_starts(options, projected)
                choices = list(options.values())
                trial = choices[_nominate(np.array([p.score for p in choices]))]
                if panel is not before or trial is not direct:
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


def _search(grid, start, blocks, data, gaps, events, rivals, polished):
    events.append(_record(start, "initial", True))
    # A good fragment on the wrong background looks disposable. Let
    # each starting panel repair those joins before testing any deletion.
    edits = []
    prepared = _unique(grid, polish(grid, start, edits, rivals), edits)
    events.append(_record(prepared, "initial refinement", True, initial=start.score,
                          edits=edits, omitted=omissions(edits)))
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
        trial = fit(grid, paths, panel.frequency)
        event = _record(trial, "reattach", False, gain=trial.score-panel.score, proposed_gain=gain,
                        cut=cut, rows=(i, j), side=side)
        history.append(event)
        trials.append((trial, event))
    peak = max((p.score for p, _ in trials), default=-np.inf)
    best = [(p, e) for p, e in trials if peak-p.score <= _SCORE_TOLERANCE]
    winner = panel
    if peak > panel.score + _SCORE_TOLERANCE and len(best) == 1:
        winner, event = best[0]
        event["accepted"] = True
        rivals.append(panel)
    rivals.extend(p for p, _ in trials if p is not winner)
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
    # Competing linkages can be rearrangements of the same local copies.
    # Profile the ordering for each proposed set of copies once. Keep all
    # transmissions for the later ambiguity and owner comparison.
    classes = {}
    base = _roster_score(grid, panel)
    for trial, event in trials:
        key = np.sort(trial.paths, axis=1).tobytes()
        classes.setdefault(key, []).append((_roster_score(grid, trial), trial, event))
    leaders = []
    for group in classes.values():
        peak = max(t[0] for t in group)
        if peak < base-_SCORE_TOLERANCE:
            continue
        best = [t for t in group if peak-t[0] <= _SCORE_TOLERANCE]
        if len(best) == 1:
            leaders.append(best[0])
        else:
            history.append(dict(operation="split tie", count_margin=0., tied=len(best)))
    best = []
    peak = base
    for value, trial, event in sorted(leaders, key=lambda t: -t[0]):
        if peak-value > _SCORE_TOLERANCE:
            break
        margin, private = _separation(grid, blocks, data, gaps, trial, panel)
        event.update(_count_evidence(trial, panel, margin, private, gain=value-base))
        if margin > _SCORE_TOLERANCE:
            best.append((trial, event))
            peak = max(peak, value)
    if len(best) != 1:
        if best:
            history.append(dict(operation="split tie", count_margin=0., tied=len(best)))
        return panel
    winner, decision = best[0]
    decision["accepted"] = True
    rivals[:] = [t for t in rivals if t is not winner]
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
    """Resolve a revisited count against its strongest scored arrangement.

    Deleting and regrowing a row can leave a better panel of the same
    width in the history. The alternative needs its own private-sequence
    evidence. Compare it to the strongest stored smaller panel or its
    coherent projection, whichever fits better. Keep unresolved ties
    in the identity comparison. One projection and one full separation
    add at most cubic work in the largest panel width.
    """
    from .path_projection import project

    k = len(panel.frequency)
    same = [i for i, r in enumerate(rivals) if len(r.frequency) == k]
    if k == 1 or not same:
        return panel
    prices = {i: _roster_score(grid, rivals[i]) for i in same}
    index = max(same, key=prices.get)
    best = rivals[index]
    if prices[index] <= _roster_score(grid, panel) + _SCORE_TOLERANCE:
        return panel
    leader = _signature(best.paths)
    if any(prices[i] >= prices[index] - _SCORE_TOLERANCE and _signature(rivals[i].paths) != leader
           for i in same):
        return panel
    lower = [r for r in rivals if len(r.frequency) == k-1]
    projected, _ = project(grid, best)
    key = _signature(projected)
    if not any(_signature(r.paths) == key for r in lower):
        lower.append(fit(grid, projected))
        rivals.append(lower[-1])
    other = max(lower, key=lambda r: _roster_score(grid, r))
    margin, private = _separation(grid, blocks, data, gaps, best, other)
    accept = margin > _SCORE_TOLERANCE
    history.append(_record(best, "contest", accept, gain=best.score-panel.score, lower=other.score,
                           **_count_evidence(best, other, margin, private,
                                            gain=_roster_score(grid, best)-_roster_score(grid, other))))
    if accept:
        rivals[index] = panel
        return best
    return panel


def _origin_score(whole, charge, contrast, sharing):
    """Weigh all possible inherited mosaics against independent origins.

    An omission h has odds exp(-D_h) and changes the log prior for
    its K biological founders by sharing[h]. The odds denominator
    includes retaining all origins. Hence whole + charge + max(sharing)
    bounds the score. The contrasts are conditional composite evidence.
    """
    shift = min(0., float(contrast.min()))
    odds = shift-contrast
    inherited = np.logaddexp.reduce(odds+sharing)
    total = np.logaddexp(shift, np.logaddexp.reduce(odds))
    return float(whole + charge + (inherited-total))


def _interior(grid, panel, history):
    """The same fixed-frequency rank proposes one internal shared tract."""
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
    if len(top) > 1:
        history.append(dict(operation="shared interval", tied=True, omitted=len(top)))
        return ()
    paths, info = top[0]
    return [(fit(grid, paths), dict(info, proposed_gain=peak))]


def _junction_measure(paths, starts, gaps):
    """Genetic measure of unchanged and distinct reciprocal connections.

    A single exchange can move anywhere between the nearest unequal
    bins on each side without changing its two words. A point outside
    their first and last distinguishing centers only changes names.
    Equal prior odds of zero and one event follow by conditioning a
    Poisson(1) opportunity on at most one. Measure time in Morgans,
    summed over unordered pairs, leaving the normalization implicit.
    """
    coordinate = np.r_[0., np.cumsum(gaps)]
    center = .5*(coordinate[starts] + coordinate[np.r_[starts[1:], len(coordinate)]-1])
    k = paths.shape[1]
    length = coordinate[-1]
    unchanged = length * (k*(k-1)//2)
    for i in range(k):
        for j in range(i):
            diff = np.flatnonzero(paths[:, i] != paths[:, j])
            span = center[diff[-1]] - center[diff[0]] if len(diff) else 0.
            unchanged += length-span
    return unchanged, center


def _owner_phase(grid, gaps, selected, history, rivals):
    """Can the surviving owners be reconnected after omitting one transmission?

    Hold the selected symbols and biological count fixed. Reuse the
    ordinary bounded suffix nominations and whole fit. Only the phase
    comparison pays for a latent junction in the displayed K-subset.
    Its best score cannot increase the K+1 class score.
    """
    paths = selected.paths
    unchanged, center = _junction_measure(paths, grid.starts, gaps)
    if unchanged <= 0.:
        return selected
    start = fit(grid, paths, selected.frequency)
    base = start.score + _shared_labels(grid, paths)[0]
    messages = grid.messages(start, swaps=True)
    edits = []
    options = [(0., selected, None)]
    for _, proposal, info in _exchanges(grid, start, messages, edits):
        if len(set(_signature(proposal))) != len(selected.frequency):
            continue
        i, j = info["rows"]
        diff = np.flatnonzero(paths[:, i] != paths[:, j])
        p = np.searchsorted(diff, info["cut"])
        mass = center[diff[p]] - center[diff[p-1]]
        if mass <= 0.:
            continue
        log_odds = log(mass) - log(unchanged)
        other = fit(grid, proposal, start.frequency)
        gain = other.score + _shared_labels(grid, proposal)[0] + log_odds - base
        options.append((gain, other, dict(**info, log_odds=log_odds)))

    peak = max(gain for gain, _, _ in options)
    leaders = [(trial, detail) for gain, trial, detail in options if peak-gain <= _SCORE_TOLERANCE]
    winner, detail = leaders[0]
    if len(options) > 1 or edits:
        history.append(_record(winner, "biological exchange", winner is not selected,
                               gain=peak, tested=len(options)-1, tied=len(leaders),
                               junction=detail, omitted=omissions(edits), edits=edits))
    # An unresolved link at the exchange point touches both new rows.
    # On either side, carry the original row with the corresponding arm.
    pending = set(selected.untested)
    for event in edits:
        pending.update(event.get("affected", ()))
    if detail:
        cut = detail["cut"]
        i, j = detail["rows"]
        swap = {i: j, j: i}
        pending = {(h, b) for h, b in pending if b <= cut} | {
            (swap.get(h, h), b) for h, b in pending if b >= cut}
    if detail or len(leaders) > 1:
        for gain, other, _ in options:
            if other is not winner:
                rivals.append(replace(other, score=selected.score+(gain-peak)))
    return replace(winner, score=selected.score, untested=tuple(sorted(pending)))


def _ownership(grid, blocks, data, gaps, panel, history, rivals):
    """Select a transmission and assign its K biological founders.

    A split or a reattachment can introduce a new set after the earlier
    fixed-width search. Refine with all carriers present. Give every
    stationary co-winner the same origin comparison. Its raw score alone
    cannot prove a tie or resolve one. Profile K omissions on one
    representative only. Other tied transmissions constrain identity
    wherever no omission can reproduce a displayed path.
    """
    from .path_novelty import origin_contrasts

    m = len(panel.frequency) + 1
    charge = _row_charge(grid, m, multiplicity=m)
    base = _shared_labels(grid, panel.paths)[0]

    # Key by complete unordered set. The same paths can arrive more
    # than once. No observation gains weight from a second nomination.
    original = _signature(panel.paths)
    scored = {original: (panel.score, panel, None, None, None)}
    best = panel.score

    def compete(trial, prior, index=None):
        nonlocal best
        key = _signature(trial.paths)
        if len(set(key)) != len(trial.frequency):
            return None
        contrast = None
        if len(key) == m:
            contrast = origin_contrasts(data, blocks, grid, trial, gaps)
            score = _origin_score(trial.score, charge, contrast, prior[1:])
            if index is None:
                index = len(rivals)
                rivals.append(trial)
        else:
            score = trial.score + prior[0]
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

    # The strongest possible sharing prior bounds the class likelihood.
    bounds = []
    for i in offers.values():
        trial = rivals[i]
        prior = _shared_labels(grid, trial.paths)-base
        bounds.append((trial.score + charge + prior[1:].max(), i, prior))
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
            value = compete(trial, _shared_labels(grid, trial.paths)-base)
            if value is not None:
                batch.append((trial, value, details))
        for trial, value, details in batch:
            accepted = value-start > _SCORE_TOLERANCE and best-value <= _SCORE_TOLERANCE
            shown = replace(trial, score=value) if len(trial.frequency) < m else trial
            history.append(_record(shown, operation, accepted, gain=value-start, adjusted=value, **details))

    (best, source, index, sharing, contrast), *ties = leaders()

    def omission_support(prior, evidence):
        # Conditional on an inherited word, the same terms as in
        # _origin_score give the relative support for each omission.
        support = prior[1:] - evidence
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
        if _signature(source.paths) != original:
            source = replace(source, first_rival=len(rivals))
        for price, other, j, _, _ in scored.values():
            if j is None and other is not source:
                rivals.append(replace(other, score=price))
        return projected(source)

    # All K-subsets explain the same emitted likelihood. Only their
    # differences in biological support enter the within-set comparison.
    choices = []
    for h in range(m):
        paths = np.delete(source.paths, h, axis=1)
        choices.append(panel if _signature(paths) == original else fit(grid, paths))
    biological = [t.score for t in choices]
    support, peak, equal = omission_support(sharing, contrast)
    drop = next((h for h in equal if choices[h] is panel), equal[0])
    # The winning roster represents the full class score. Other members
    # retain exactly their within-class likelihood gaps, including ties.
    selected = projected(choices[drop])
    if source.untested:
        # Reusing the incoming K fit can permute the surviving words.
        labels = {row.tobytes(): i for i, row in enumerate(selected.paths.T)}
        cuts = ((labels[source.paths[:, i].tobytes()], b) for i, b in source.untested if i != drop)
        selected = replace(selected, untested=tuple(sorted(set(selected.untested).union(cuts))))
    alternatives = [replace(p, score=float(best + (support[h] - peak)))
                    for h, p in enumerate(choices) if h != drop]
    event = _record(selected, "origin", True, changed=choices[drop] is not panel,
                    transmitted=index, omitted_row=drop, tied_rows=equal,
                    biological_scores=biological, sharing_log_ratios=sharing[1:].tolist(),
                    derived_contrasts=contrast.tolist(), conditional_support=support.tolist(),
                    gain=best-panel.score)
    history.append(event)
    # One representative of tied origins cannot decide their phase.
    unresolved = len(equal) > 1 or bool(selected.tied_origins)
    if unresolved:
        if not any(p is panel for p in choices):
            alternatives.append(panel)
    elif choices[drop] is not panel:
        from .path_profile import assignments

        scores = assignments(grid, blocks, data, gaps, source, (panel, selected), drop)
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
        unresolved = abs(delta) <= _SCORE_TOLERANCE
    # Earlier same-width fits supplied nominations on another scale.
    # Keep their positions for the history and any tied transmissions.
    first = len(rivals)
    rivals.extend(alternatives)
    # Phase the retained owner set once. A re-phased word is not
    # another emitted copy to project back into the original set.
    if not unresolved:
        selected = _owner_phase(grid, gaps, selected, history, rivals)
    return replace(selected, first_rival=first)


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


def reconstruct(grid, blocks, data, morgans, room=None):
    """One adaptive hierarchy from all initial block panels to each supported chromosome."""
    from .path_hierarchy import assemble

    basis = path_sum.centered(grid.transfer, grid.offsets, grid.map_work)
    return assemble(replace(grid, basis=basis), blocks, data, morgans, room)


def solve(grid, blocks, data, gaps, joined, room):
    """The same evidence, count search and repair on each disjoint parent span.

    Retain the proposed mesh as a complete competing arrangement.
    The carrier profile is a second nomination on this same grid.
    Growth, ownership and all comparisons use the signed observations.
    """
    history, rivals = [], []
    start = grid.initial
    polished = {}
    # Each start goes through the same count and linkage search. Resolve
    # revisited counts within it before the two settled arrangements meet.
    from . import path_resolution

    settled = {}

    def explore(offer, events):
        alternatives = []
        candidate = _search(grid, offer, blocks, data, gaps, events, alternatives, polished)
        key = _signature(candidate.paths)
        if key not in settled:
            capacity = len(start.frequency) + max(len(offer.frequency), len(candidate.frequency))
            current, work = path_resolution.settle(grid, candidate, events, alternatives, capacity, len(gaps)+1)
            trial = _extend(grid, blocks, data, gaps, current, events, alternatives, room, work)
            settled[key] = _finalists(grid, blocks, data, gaps, trial, events, alternatives)
        rivals.extend(alternatives)
        return settled[key]

    panel = explore(start, history)
    completion = None
    if joined is not None and _signature(joined.paths) != _signature(start.paths):
        edits = []
        other = explore(joined, edits)
        event = dict(operation="parent search", proposed=len(joined.frequency), edits=edits,
                     omitted=omissions(edits))
        history.append(event)
        if _signature(panel.paths) != _signature(other.paths):
            from . import path_profile

            panel, completion = path_profile.compare(grid, blocks, data, gaps, panel, other, history, rivals)
    _transmissions(grid, panel, polished, history, rivals, room)
    selected = _ownership(grid, blocks, data, gaps, panel, history, rivals)
    # Ownership may have changed a word or its fitted weight. A changed
    # score alone does not affect the conditional allele proposals.
    if selected.paths is not panel.paths or selected.frequency is not panel.frequency:
        completion = None
    return (selected, history, rivals), completion
