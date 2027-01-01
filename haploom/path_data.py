"""One observation law for chromosome linking, allele refits and re-selection.

For each sample, the two orderings of a heterozygote have likelihoods
H1(1+s) and H1(1−s). A representative read can stay on the same copy
across a physical gap. Genetic distance acts on the ancestry separately.
Only candidate rows and their uncertainty come from the local selection.
Its in-sample score does not enter the chromosome likelihood again.
"""

import math
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from numba import literally, njit

from . import local
from .local_copy import bit_weights
from .local_sweep import LOG, _log, _mix, _mix_orders, _mul, _weighted
from .local_release import redraw_share
from .read_dependence import ReadDependence, _view


@dataclass(frozen=True)
class PathData:
    """All arrays have retained sites in input order. Positions are in bp.

    Both components of the background mixture act on the same genotype.
    The signed contrast includes the probability of retention. A local
    search receives the marker correction before canonical ordering
    and retains its existing cohort outlier law.
    """

    log_ratio: np.ndarray
    heterozygote_skew: np.ndarray
    persistence: np.ndarray
    raw: local.LocalBlock
    bp: np.ndarray
    reach_bp: np.ndarray
    swapped: np.ndarray | None
    outlier: float
    marker_rate: np.ndarray | None = None
    sharing: ReadDependence | None = None

    @cached_property
    def adjusted(self):
        """Private calibration workspace on the original retained axis."""
        return replace(self, marker_rate=np.zeros_like(self.heterozygote_skew),
                       log_ratio=self.log_ratio.copy(), heterozygote_skew=self.heterozygote_skew.copy())

    @property
    def background(self):
        return self.raw.background

    @property
    def observed(self):
        return self.raw.observed

    def block(self, sites, sample_map, row_room):
        """Restrict a contiguous run of selected sites to its own left edge."""
        seen = self.observed[:, sites]
        span = self.raw.gaps[sites[0]:sites[-1]]
        gaps = np.add.reduceat(span, sites[:-1] - sites[0], dtype=float)
        skew = self.raw.heterozygote_skew
        room = local.PanelRoom.limits(row_room)
        block = local.LocalBlock(self.raw.log_gl[:, sites], self.background[:, sites], seen, gaps,
                                 sample_map, room.rows, None if skew is None else skew[:, sites],
                                 archive_room=room.archive, precision=self.raw.precision)
        # Use the first selection's physical projection. Recompute both
        # read edges and depth exposure for exactly this block's markers.
        block = local._projected(block, self.raw.depth[:, sites], self.bp[sites], None, self.sharing).block
        if self.marker_rate is not None:
            block = local._mixed(block, self.marker_rate[:, sites])
        return block


def centered(block, outlier):
    """Center by the same projection that supplies the background draw."""
    mixed, skew, background = local._observations(block, outlier)
    ratio = mixed - background
    ratio[~block.observed] = 0.
    return ratio, 0. if skew is None else np.where(block.observed, skew, 0.)


def prepare_data(log_gl, background, observed, bp, *, depth, sharing=None, outlier, map_work=map,
                 heterozygote_skew=None, swapped=None, gaps=None, precision=None):
    """Prepare all incoming physical edges before making cuts in a chromosome.

    Reuse discovery's observation law. Batches span whole sample rows, so
    a tile seam, an unobserved site or a different CPU grant cannot create
    or remove a molecular boundary. Missing data have unit emission.
    """
    gl = _view(log_gl, np.float64)
    q = _view(background, np.float64)
    positions = _view(bp, np.int64)
    observed = _view(observed, np.bool_)
    depth = _view(depth, np.int64)
    n, length = observed.shape
    if (gl.shape != (n, length, 3) or q.shape != gl.shape or depth.shape != observed.shape
            or positions.shape != (length,) or np.any(np.diff(positions) <= 0)):
        raise ValueError("expected aligned founder GLs, cohort, depths and increasing retained positions")
    if not 0. <= outlier <= 1.:
        raise ValueError("expected an outlier probability")
    skew = None if heterozygote_skew is None else _view(heterozygote_skew, np.float64)
    swapped = None if swapped is None else _view(swapped, np.bool_)
    if ((skew is not None and skew.shape != observed.shape)
            or (swapped is not None and swapped.shape != positions.shape)):
        raise ValueError("expected sample by marker read contrast and one coding per marker")
    if sharing is not None and (sharing.weights.shape != (n, len(sharing.upper_bp))
                                or sharing.reach_bp.shape != (n,)):
        raise ValueError("read dependence and observation axes differ")
    reach = np.zeros(n, np.int64) if sharing is None else sharing.reach_bp
    seen = observed & (depth > 0)
    if precision is not None:
        if len(precision.weight) != n:
            raise ValueError("measurement and observation axes differ")
        # Keep the public ID axis. A repeated measurement contributes
        # no extra observations, including during a feedback pass.
        seen &= precision.weight[:, None] > 0.
    raw = local.LocalBlock(gl, q, seen, gaps, heterozygote_skew=skew, depth=depth, precision=precision)
    ratio = np.empty_like(gl)
    signed = np.zeros((n, length))
    rho = np.zeros_like(signed)
    step = max(1, 1024 // max(1, length))

    def prepare(first):
        r = slice(first, first+step)
        block = local.LocalBlock(gl[r], q[r], seen[r], gaps,
                                 heterozygote_skew=None if skew is None else skew[r])
        if sharing is not None and skew is not None:
            block = local._linked(block, depth[r], positions, (sharing.upper_bp, sharing.weights[r]))
            rho[r] = block.persistence
        ratio[r], signed[r] = centered(block, outlier)

    for _ in map_work(prepare, range(0, n, step)):
        pass
    return PathData(ratio, signed, rho, raw, positions, reach, swapped, outlier, sharing=sharing)


@njit(cache=True, nogil=True)
def _donor_cuts(gaps, law, groups, failure, tolerance, mark):
    """Offer cuts where a row is better predicted by a single donor redraw.

    For each probe, exclude it from the donor pool. Conditional on the
    marker, z is twice the probability of an allele match minus one.
    One group reversal leaves a match unchanged. Either bit failing
    makes the match fair. Include that same uncertainty in the Jeffreys
    prediction from all other rows plus one fair pseudo-observation.

    Marginalize uniform donors independently on each side, including
    redraws to the same donor. Compare the integrated one-event Poisson
    mass to intact copying plus the unrelated prediction. Only the cut
    locations survive. Never add this proposal score to the read fit.
    Use the whole discovery span so narrow initial bins cannot hide
    the flanks. Gaps are integrated redraw intensities. O(K² L) work, O(L) scratch.
    """
    n, k = law.shape[:2]
    span = gaps.sum()
    if k < 3 or span <= 0.:
        return
    cost = math.log(k-1)
    left, right = np.empty(n), np.empty(n)
    terms, predictive = np.empty(n), np.empty(n)
    for i in range(k):
        left[:] = right[:] = -np.inf
        predictive[:] = 0.
        for j in range(k):
            if i == j:
                continue
            total = 0.
            for t in range(n):
                # Compute 2 P(match) directly. Opposite modal bits can
                # have a representable overlap even when z rounds to -1.
                shared = groups[i,t] == groups[j,t]
                a, b = (LOG+5, LOG) if shared else (LOG+2, LOG+3)
                match = np.logaddexp(law[t,i,a]+law[t,j,a], law[t,i,b]+law[t,j,b])
                fair = 2.*failure[t]/k
                terms[t] = np.logaddexp(math.log(fair), math.log1p(-fair)+math.log(2.)+match)
                predictive[t] += math.expm1(terms[t])
                total += terms[t]
                left[t] = np.logaddexp(left[t], total)
            total = 0.
            for t in range(n-1, -1, -1):
                total += terms[t]
                right[t] = np.logaddexp(right[t], total)

        background = 0.
        bridge = -np.inf
        for t in range(n):
            background += math.log1p(predictive[t]/k)
            if t:
                terms[t] = left[t-1] + right[t] + math.log(gaps[t-1])
                bridge = np.logaddexp(bridge, terms[t])
        intact = left[-1] - cost - span
        if bridge - 2.*cost - span <= np.logaddexp(intact, background) + tolerance:
            continue
        # On a split median offer both ends. Positive mass alone
        # may place a cut, so zero-distance groups stay together.
        for direction in (1, -1):
            mass = 0.
            for offset in range(n-1):
                t = 1+offset if direction > 0 else n-1-offset
                mass += math.exp(terms[t]-bridge)
                if mass >= .5 - 1.e-10:
                    mark[t] = True
                    break


def donor_cuts(gaps, bounds, release, tolerance):
    """Freeze the union over the original tied leaders before choosing one."""
    gaps = _view(gaps, np.float64)
    failure = _view(release.failure_probability, np.float64)
    leaders = getattr(release, "tied_evidence", ()) or (
        (release.bit_log_odds, release.orientation_log_odds, release.orientation_groups),)
    mark = np.zeros(len(gaps)+2, bool)
    mark[bounds] = True
    for bit, sign, groups in leaders:
        _donor_cuts(gaps, _view(bit_weights(bit, sign), np.float64),
                    _view(groups, np.int64), failure, tolerance, mark)
    return np.flatnonzero(mark)


def site_alleles(release):
    """Raw conditional probabilities before one possible named-row redraw."""
    failure = _view(release.failure_probability, np.float64)
    groups = _view(release.orientation_groups.T, np.int64)
    law = bit_weights(release.bit_log_odds, release.orientation_log_odds)
    return _view(law, np.float64), groups, failure


@njit(nogil=True)
def site_evidence(gl, q, h, skew=0., linear=False):
    """Integrate one redraw over the two orders of every allele pair.

    With chance h each distinct named bit alone is redrawn fairly. In a
    heterozygote each bit can then turn the pair homozygous with chance
    h/2. Repeated labels share the same draw. An unknown partner uses
    the background marginal, so only its named partner may redraw.
    """
    a, b, c = gl[0], gl[1], gl[2]
    if linear:
        a, b, c = math.exp(a), math.exp(b), math.exp(c)
        plus, minus = b*(1.+skew), b*(1.-skew)
    else:
        plus, minus = b+math.log1p(skew), b+math.log1p(-skew)
    even = _mix(a, c, .5, linear)
    distinct = (_mix(a, b, h, linear), _mix(plus, even, h, linear),
                _mix(minus, even, h, linear), _mix(c, b, h, linear))
    repeated = _mix(a, c, .5*h, linear), _mix(c, a, .5*h, linear)
    ref, alt = q[0]+.5*q[1], q[2]+.5*q[1]
    x = _weighted(a, plus, ref, alt, linear)
    y = _weighted(minus, c, ref, alt, linear)
    u = _weighted(a, minus, ref, alt, linear)
    v = _weighted(plus, c, ref, alt, linear)
    lone = (_mix(x, y, .5*h, linear), _mix(y, x, .5*h, linear),
            _mix(u, v, .5*h, linear), _mix(v, u, .5*h, linear), _weighted(a, c, ref, alt, linear))
    return distinct, repeated, lone


@njit(inline="always")
def pair_terms(evidence, alleles, groups, i, j, linear):
    """Likelihoods for i, j and j, i. The unknown label is −1."""
    (a, b, c, d), repeated, lone = evidence
    if i < 0 and j < 0:
        unit = 1. if linear else 0.
        return unit, unit
    offset = 0 if linear else LOG
    if i < 0 or j < 0:
        known = max(i, j)
        ref, alt = alleles[known, offset+2], alleles[known, offset+3]
        lead = _mix_orders(ref, alt, lone[0], lone[1], linear)
        follow = _mix_orders(ref, alt, lone[2], lone[3], linear)
        return (lead, follow) if i >= 0 else (follow, lead)
    ref, alt = alleles[i, offset+2], alleles[i, offset+3]
    if i == j:
        common = _mix_orders(ref, alt, repeated[0], repeated[1], linear)
        return common, common
    if groups[i] == groups[j]:
        # One sign event reverses both labels. Use the conditional
        # masses for the two independent bits inside this mixture.
        keep, flip = alleles[i, offset+1], alleles[i, offset+4]
        a, d = _mix_orders(keep, flip, a, d, linear), _mix_orders(keep, flip, d, a, linear)
        b, c = _mix_orders(keep, flip, b, c, linear), _mix_orders(keep, flip, c, b, linear)
        ref, alt = alleles[i, offset+5], alleles[i, offset]
        left, right = alleles[j, offset+5], alleles[j, offset]
    else:
        left, right = alleles[j, offset+2], alleles[j, offset+3]
    x = _mix_orders(left, right, a, b, linear)
    y = _mix_orders(left, right, c, d, linear)
    u = _mix_orders(left, right, a, c, linear)
    v = _mix_orders(left, right, b, d, linear)
    return _mix_orders(ref, alt, x, y, linear), _mix_orders(ref, alt, u, v, linear)


@njit(inline="always")
def exchange(rho, linear):
    flip = .5*(1.-rho)
    return (1.-flip, flip) if linear else (math.log1p(-flip), math.log(flip))


@njit(inline="always")
def transfer_step(x, y, stay, flip, u, v, linear):
    """Incoming role exchange, then emission in each outgoing order."""
    return (_mul(_mix_orders(stay, flip, x, y, linear), u, linear),
            _mul(_mix_orders(stay, flip, y, x, linear), v, linear))


@njit(nogil=True)
def _piece(n, start, stop, packet, matrix, linear):
    """Multiply exchange and emission factors over [start, stop) in site order.

    An incoming exchange belongs to the site on its right. Even a repeated
    local label may denote two different paths. Retain the entire operator
    in such a bin so that flanking sites can distinguish their order.
    """
    linear = literally(linear)
    gl, background, skew, rho, sites, alleles, groups, shares, owner = packet
    width = len(matrix)
    matrix[:, :, 0] = 1. if linear else 0.
    matrix[:, :, 1] = 0. if linear else -math.inf
    for t in range(start, stop):
        site = sites[t]
        stay, flip = exchange(rho[n, site], linear)
        evidence = site_evidence(gl[n, site], background[n, site], shares[t], skew[n, site], linear)
        for i in range(-1, width-1):
            for j in range(-1, i+1):
                same = j >= 0 and owner.size and owner[t, i] == owner[t, j]
                u, v = pair_terms(evidence, alleles[t], groups[t], i, i if same else j, linear)
                x, y = matrix[i, j, 0], matrix[i, j, 1]
                matrix[i, j, 0], matrix[i, j, 1] = transfer_step(x, y, stay, flip, u, v, linear)
                if i != j:
                    x, y = matrix[j, i, 0], matrix[j, i, 1]
                    matrix[j, i, 0], matrix[j, i, 1] = transfer_step(x, y, stay, flip, v, u, linear)


@njit(nogil=True)
def _compose(out, piece, first, linear):
    """Each ordered pair owns one row of a positive 2x2 operator."""
    for i in range(len(out)):
        for j in range(len(out)):
            a, b = _log(piece[i, j, 0], linear), _log(piece[i, j, 1], linear)
            if not first:
                c, d = _log(piece[j, i, 0], linear), _log(piece[j, i, 1], linear)
                x, y = out[i, j, 0], out[i, j, 1]
                a, b = np.logaddexp(x+a, y+d), np.logaddexp(x+b, y+c)
            out[i, j, 0], out[i, j, 1] = a, b


# Replacing each graded evidence by its minimum over orders and dosage
# lower-bounds every entry by the exchange-only matrix times their product.
# Its off-diagonal is (1−prod(rho))/2, either zero or at least 2^-54 for
# binary64 inputs. Reserve this exponent room and four bits for rounding.
_ROOM = -math.log(np.finfo(np.float64).tiny) - 58.*math.log(2.)


@njit(nogil=True)
def _stop(gl, skew, sites, start, stop):
    """Largest safe ordinary-coordinate piece, using log bounds in both directions."""
    room = _ROOM
    for t in range(start, stop):
        site = sites[t]
        a, b, c = gl[site]
        room -= max(abs(a), abs(c), abs(b)-math.log1p(-abs(skew[site])))
        if room < 0.:
            return t
    return stop


@njit(cache=True, nogil=True)
def _scores(gl, background, skew, rho, sites, cuts, offsets, alleles, groups,
            shares, owner, first, stop, result):
    """Recompute the entire transfer for each requested bin, including revisions."""
    packet = gl, background, skew, rho, sites, alleles, groups, shares, owner
    width = alleles.shape[1]+1
    matrix = np.empty((width, width, 2))
    for n in range(first, stop):
        for b in range(len(cuts)-1):
            pos = offsets[b]
            out = result[n, pos:pos+width*width].reshape((width, width, 2))
            start, stop_t = cuts[b], cuts[b+1]
            while start < stop_t:
                end = _stop(gl[n], skew[n], sites, start, stop_t)
                if end > start:
                    _piece(n, start, end, packet, matrix, True)
                else:
                    _piece(n, start, start+1, packet, matrix, False)
                _compose(out, matrix, start == cuts[b], end > start)
                start = max(start+1, end)


def marginal_scores(scores):
    """Forget both orders at a bin boundary under a uniform incoming role."""
    conditional = np.logaddexp(scores[..., 0], scores[..., 1])
    return np.logaddexp(conditional, np.swapaxes(conditional, -1, -2)) - math.log(2.)


def block_scores(data, release, sites, cuts, *, map_work=map):
    """Log transfers [sample, interval, row, row, channel], unexplained row last.

    Input sites are the increasing retained indices of one selected panel.
    Cuts partition those columns into disjoint half-open bins. For row pair
    (i,j) the two entries represent retaining or exchanging incoming order,
    including the physical edge into each bin. This stores one row of a
    2×2 transfer. Pair (j,i) stores the other row in reversed order.

    Work is O(N L R²) for N samples, L sites and R local labels including
    the unexplained state. The result uses 16 N B R² bytes for B bins.
    Each worker uses 16 R² bytes of scratch plus fixed-size local tuples.
    """
    n, bins, width = len(data.observed), len(cuts)-1, len(release.bit_log_odds)+1
    offsets = np.arange(bins+1)*width**2
    output = np.empty((n, bins*width**2, 2))
    pack_scores(data, [(release, sites, cuts, offsets)], output, map_work)
    return output.reshape(n, bins, width, width, 2)


def _packet(release, sites, cuts, offsets, length):
    sites, cuts = _view(sites, np.int64), _view(cuts, np.int64)
    if (not len(cuts) or cuts[0] != 0 or cuts[-1] != len(sites) or np.any(np.diff(cuts) <= 0)
            or len(sites) and (sites[0] < 0 or sites[-1] >= length or np.any(np.diff(sites) <= 0))):
        raise ValueError("expected a partition of increasing retained indices")
    alleles, groups, failure = site_alleles(release)
    if groups.shape != (len(sites), alleles.shape[1]) or failure.shape != (len(sites),):
        raise ValueError("selected panel and retained indices differ")
    width = alleles.shape[1]+1
    indices = _view(offsets[:-1], np.int64)
    shares = _view(redraw_share(failure, max(1, width-1)), np.float64)
    owner = _view(np.empty((0, 0)), np.int64)  # Original local rows have distinct owners.
    return sites, cuts, indices, alleles, groups, shares, owner


def pack_scores(data, plans, transfer, map_work, *, pair=None):
    """Write disjoint sample and block slices on one ordered map.

    The packet is shared by all sample tiles of a block. A target of
    four tiles per worker, weighted by site-pair work, keeps short and
    long chromosomes on the same path. Each marginal projection owns
    only its assigned cells, bounded together by one packed grid.
    """
    n, length = data.observed.shape
    observed = np.empty((len(plans), n), bool) if pair is not None else None
    common = (_view(data.log_ratio, np.float64), data.background,
              _view(data.heterozygote_skew, np.float64), _view(data.persistence, np.float64))
    costs = [max(1, len(sites)*(1+len(row.bit_log_odds))**2) for row, sites, _, _ in plans]
    tiles = 4*getattr(map_work, "workers", 1)
    target = max(4096, -(-n*sum(costs) // tiles))

    def tasks():
        for block, (plan, cost) in enumerate(zip(plans, costs, strict=True)):
            packet = _packet(*plan, length)
            offsets = plan[3]
            columns = slice(offsets[0], offsets[-1])
            step = max(1, target // cost)
            for start in range(0, n, step):
                yield block, packet, columns, start, min(start+step, n)

    def score(task):
        block, packet, columns, first, stop = task
        _scores(*common, *packet, first, stop, transfer)
        if pair is not None:
            # Retain coverage on the actual fitted marker set. A lack of
            # observed bases is independent of the proposed founder rows.
            observed[block, first:stop] = data.observed[first:stop, packet[0]].any(axis=1)
            width = packet[3].shape[1]+1
            view = transfer[first:stop, columns].reshape(stop-first, -1, width, width, 2)
            pair[first:stop, columns] = marginal_scores(view).reshape(stop-first, -1)

    for _ in map_work(score, tasks()):
        pass
    return observed
