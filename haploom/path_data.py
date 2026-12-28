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
from .local_sweep import _log, _mix, _mix_orders, _mul, _weighted
from .local_release import redraw_share
from .read_dependence import _view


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
        rho = self.persistence[:, sites]
        # The first observation may follow missing positions. It has no
        # earlier role in this block, even if the chromosome had one.
        rho[:, 0] = 0.
        rho[np.arange(len(seen)), seen.argmax(axis=1)] = 0.
        span = self.raw.gaps[sites[0]:sites[-1]]
        gaps = np.add.reduceat(span, sites[:-1] - sites[0], dtype=float)
        skew = self.raw.heterozygote_skew
        block = local.LocalBlock(self.raw.log_gl[:, sites], self.background[:, sites], seen, gaps,
                                 sample_map, row_room, None if skew is None else skew[:, sites], rho)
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
                 heterozygote_skew=None, swapped=None, gaps=None):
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
    raw = local.LocalBlock(gl, q, seen, gaps, heterozygote_skew=skew)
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
    return PathData(ratio, signed, rho, raw, positions, reach, swapped, outlier)


def site_alleles(release):
    """Raw conditional probabilities before one possible named-row redraw."""
    failure = _view(release.failure_probability, np.float64)
    groups = _view(release.orientation_groups.T, np.int64)
    p = release.alt_probability.T
    keep = release.row_orientation.T
    ref = keep*(1.-p) + (1.-keep)*p
    alt = keep*p + (1.-keep)*(1.-p)
    return _view(np.stack((p, keep, ref, alt), axis=2), np.float64), groups, failure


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
    if i < 0 or j < 0:
        known = max(i, j)
        ref, alt = alleles[known, 2], alleles[known, 3]
        lead = _weighted(lone[0], lone[1], ref, alt, linear)
        follow = _weighted(lone[2], lone[3], ref, alt, linear)
        return (lead, follow) if i >= 0 else (follow, lead)
    ref, alt = alleles[i, 2], alleles[i, 3]
    if i == j:
        common = _weighted(repeated[0], repeated[1], ref, alt, linear)
        return common, common
    if groups[i] == groups[j]:
        # One orientation event switches both alleles together.
        keep = alleles[i, 1]
        a, d = _mix(d, a, keep, linear), _mix(a, d, keep, linear)
        b, c = _mix(c, b, keep, linear), _mix(b, c, keep, linear)
        alt, right = alleles[i, 0], alleles[j, 0]
        ref, left = 1.-alt, 1.-right
    else:
        left, right = alleles[j, 2], alleles[j, 3]
    x = _weighted(a, b, left, right, linear)
    y = _weighted(c, d, left, right, linear)
    u = _weighted(a, c, left, right, linear)
    v = _weighted(b, d, left, right, linear)
    return _weighted(x, y, ref, alt, linear), _weighted(u, v, ref, alt, linear)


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
def _scores(gl, background, skew, rho, sites, cuts, bin_indices, alleles, groups,
            shares, owner, first, stop, result):
    """Recompute the entire transfer for each requested bin, including revisions."""
    packet = gl, background, skew, rho, sites, alleles, groups, shares, owner
    width = alleles.shape[1]+1
    matrix = np.empty((width, width, 2))
    for n in range(first, stop):
        for b in range(len(cuts)-1):
            out = result[n, bin_indices[b]]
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
    sites, cuts = _view(sites, np.int64), _view(cuts, np.int64)
    n, length = data.observed.shape
    if (not len(cuts) or cuts[0] != 0 or cuts[-1] != len(sites) or np.any(np.diff(cuts) <= 0)
            or len(sites) and (sites[0] < 0 or sites[-1] >= length or np.any(np.diff(sites) <= 0))):
        raise ValueError("expected a partition of increasing retained indices")
    alleles, groups, failure = site_alleles(release)
    if groups.shape != (len(sites), alleles.shape[1]) or failure.shape != (len(sites),):
        raise ValueError("selected panel and retained indices differ")
    width = alleles.shape[1]+1
    indices = _view(np.arange(len(cuts)-1), np.int64)
    shares = _view(redraw_share(failure, max(1, width-1)), np.float64)
    owner = _view(np.empty((0, 0)), np.int64)  # Original local rows have distinct owners.
    result = np.empty((n, len(indices), width, width, 2))
    ratio = _view(data.log_ratio, np.float64)
    skew = _view(data.heterozygote_skew, np.float64)
    persistence = _view(data.persistence, np.float64)

    def score(first):
        _scores(ratio, data.background, skew, persistence, sites, cuts, indices,
                alleles, groups, shares, owner, first, min(first+step, n), result)

    # Amortize dispatch on short blocks. Samples remain independent.
    step = max(1, 4096 // max(1, len(sites)*width**2))
    for _ in map_work(score, range(0, n, step)):
        pass
    return result
