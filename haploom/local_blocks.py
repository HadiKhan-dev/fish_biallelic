"""Choose discovery intervals on a retained chromosome and orient their evidence.

One setup unit and a smooth genetic span charge balance the cost of
starting a local fit against nearby pairs of redraws. Charging all pairs
equally split a sparse chromosome into short, poorly identified panels.
The charge now grows linearly at large spans, allowing low-information
blocks to reach farther for evidence. Each cut assigns a weighted half
gap to each neighbor. A shortfall costs one unit per missing nat
of dosage information per active sample. These are design costs, not
estimated recombination probabilities. Balance marker counts only among
equally supported partitions. Marker density alone gives no evidence for
an additional break in inheritance.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from .local import LocalBlock, _linked_marks
from .scenario import DEFAULT_DISCOVERY_CM, discovery_morgans

# A 0.25 cM pitch gives about 1% chance of a redraw on either homologue
# at two redraws per Morgan per copy. Keep the reference information goal
# (25 nats per active sample), four-site minimum and discovery width bound
# fixed across resource grants and between pilot and reconstruction.
MAX_SITES = 800
_MIN_SITES = 4
_TARGET_MORGANS = discovery_morgans(DEFAULT_DISCOVERY_CM)
_TARGET_NATS = 25.
# Weight Poisson redraw pairs a distance t apart in target units by
# (1+t²)^(-3/2). Integrating (u-t) times that weight from 0 to span u
# gives sqrt(1+u²)-1. The multiplier minimizes (1+charge)/u at u=1.
_SPAN_WEIGHT = 2. + math.sqrt(2.)
_ROUNDING = 1e-10  # Ordering only, below the resolution of map and dosage fits.
# The two orders of a 5+6 split across a plateau can round differently
# when skipped gaps are added. Compare the much smaller rounding residual
# to a fixed tolerance before using the integer balance criterion.
_LOSS_TIE = 1e-8


def project(gaps, discovery, start, stop):
    """Absolute retained indices and adjacent Morgan distances in [start, stop).

    Transitions through neutral sites compose by distance addition. Reduce
    each disjoint interval directly, avoiding subtraction of chromosome
    totals and preserving plateaus, including across storage seams.
    """
    indices = np.flatnonzero(discovery[start:stop]) + start
    if len(indices) < 2:
        return indices, np.empty(0)
    span = gaps[indices[0]:indices[-1]]
    return indices, np.add.reduceat(span, indices[:-1] - indices[0], dtype=float)


@njit(inline="always")
def _extend(x, prefix, target, best, i, j):
    # Assign half the unobserved gap to each edge, integrating the
    # same (1+t²)^(-3/2) weight from the marker to the midpoint.
    # Dense markers keep their full pitch. A desert contributes at
    # most one pitch per flank. Marker-to-marker map lengths are intact.
    left = x[i]-x[max(0, i-1)]
    right = x[min(j, len(x)-1)]-x[j-1]
    u = x[j-1]-x[i] + left/math.sqrt(4.+left*left) + right/math.sqrt(4.+right*right)
    charge = _SPAN_WEIGHT * (math.sqrt(1. + u*u)-1.)
    loss = 1. + charge + max(0., target - (prefix[j]-prefix[i]))
    return best[i, 0] + loss, best[i, 1] + (j-i)**2


@njit(inline="always")
def _prefer(new, old):
    return (new[0] < old[0] - _LOSS_TIE or
            (abs(new[0]-old[0]) <= _LOSS_TIE and new[1] < old[1]))


@njit(inline="always")
def _better(x, prefix, target, best, i, p, end):
    return _prefer(_extend(x, prefix, target, best, i, end), _extend(x, prefix, target, best, p, end))


@njit(cache=True, nogil=True)
def _cuts(x, prefix, target, minimum, maximum, mirror):
    """Globally minimize the additive cost, subject to reflection when required.

    Each segment loss is convex in a difference of ordered coordinates.
    Hence extending an end can only favour a later start over an earlier
    one. Store the winning starts and the first end each wins. Each start
    enters and leaves once, with at most one binary search for its crossing.
    Work O(D log M), space O(D) for D discovery sites and width bound M.
    """
    n = len(x)
    end = n//2 if mirror else n
    best = np.full((end+1, 2), np.inf)
    best[0] = 0.
    parent = np.zeros(end+1, np.int64)
    starts = np.empty(end+1, np.int64)
    first = np.empty(end+1, np.int64)
    front = size = 0

    # Every new candidate depends on the optimal preceding prefix. Other
    # chromosomes and the resulting block fits are independent work units.
    for j in range(minimum, end+1):
        while front+1 < size and first[front+1] <= j:
            front += 1
        i = j-minimum
        if np.isfinite(best[i, 0]):
            crossing = j
            while size > front:
                p = starts[size-1]
                a = max(j, first[size-1])
                limit = min(end, p+maximum)
                if a > limit or _better(x, prefix, target, best, i, p, a):
                    size -= 1
                    continue
                # The old start wins at a and expires immediately past limit.
                b = limit+1
                while b-a > 1:
                    mid = (a+b)//2
                    if _better(x, prefix, target, best, i, p, mid):
                        b = mid
                    else:
                        a = mid
                crossing = b
                break
            if crossing <= end:
                starts[size] = i
                first[size] = crossing
                size += 1
        p = starts[front]
        parent[j] = p
        best[j, 0], best[j, 1] = _extend(x, prefix, target, best, p, j)

    cut = parent[end]
    if mirror:
        # The two reflected prefixes meet, or flank one central block.
        optimum = np.inf, np.inf
        for i in range(max(0, (n-maximum+1)//2), end+1):
            width = n-2*i
            if 0 < width < minimum:
                continue
            left = best[i, 0], best[i, 1]
            right = _extend(x, prefix, target, best, i, n-i) if width else left
            value = left[0]+right[0], left[1]+right[1]
            if _prefer(value, optimum):
                optimum, cut = value, i

    cuts = np.empty(n, np.int64)
    count = 0
    while cut > 0:
        cuts[count] = cut
        count += 1
        cut = parent[cut]
    left = count
    if mirror:
        for i in range(left):
            if cuts[i]*2 < n:
                cuts[count] = n-cuts[i]
                count += 1
    cuts[:left] = cuts[:left][::-1].copy()
    return cuts[:count]


def _direction(*sequences):
    """Choose the smaller reading at the first distinguishable element."""
    for values in sequences:
        delta = values - values[::-1]
        at = np.flatnonzero(np.abs(delta) > _ROUNDING)
        if len(at):
            return -1 if delta[at[0]] > 0 else 1
    return 0


def partition(gaps, discovery, information, *, target_morgans=_TARGET_MORGANS,
              min_information_nats=_TARGET_NATS):
    """Disjoint retained [start, stop) spans covering the complete chromosome.

    gaps contains L-1 adjacent Morgan distances. discovery and information
    (nats per active sample) use the L retained sites. Uncovered sites do
    not contribute evidence. Only projected sites count towards MAX_SITES.
    """
    n = len(discovery)
    if not n:
        return ()
    indices, delta = project(gaps, discovery, 0, n)
    if len(indices) < 2*_MIN_SITES:
        return ((0, n),)

    info = np.asarray(information)[indices]
    direction = _direction(delta, info)
    if not direction:
        delta = .5*(delta + delta[::-1])
        info = .5*(info + info[::-1])
    step = direction or 1
    x = np.r_[0., np.cumsum(delta[::step])] / target_morgans
    prefix = np.r_[0., np.cumsum(info[::step], dtype=float)]
    cuts = _cuts(x, prefix, float(min_information_nats), _MIN_SITES, MAX_SITES, not direction)
    if direction < 0:
        cuts = len(indices)-cuts[::-1]

    # Attach omitted markers to the nearer block. Divide exact midpoint
    # plateaus evenly. A single unmatched central marker remains uncovered
    # rather than acquiring a direction from the input order.
    coordinate = np.r_[0., np.cumsum(gaps)]
    left, right = indices[cuts-1]+1, indices[cuts]
    mid = .5*(coordinate[left-1]+coordinate[right])
    a = np.clip(np.searchsorted(coordinate, mid-_ROUNDING), left, right)
    b = np.clip(np.searchsorted(coordinate, mid+_ROUNDING, side="right"), left, right)
    pairs = np.column_stack(((a+b)//2, (a+b+1)//2)).ravel()
    edges = np.r_[0, pairs[np.diff(pairs, prepend=0) > 0], n].tolist()
    return tuple(zip(edges[:-1], edges[1:], strict=True))


@dataclass(frozen=True)
class Presentation:
    """All indices map canonical positions to input positions on a projected block.

    Masks are in canonical order. balanced means the cohort has no net
    allele preference. Unoriented means neither homozygote contrast nor
    a linked heterozygote contrast can distinguish the two codings.
    """
    sample_index: np.ndarray
    site_index: np.ndarray
    flipped: np.ndarray
    balanced: np.ndarray
    unoriented: np.ndarray
    active: np.ndarray

    def samples(self, values):
        """Restore the leading sample axis."""
        out = np.empty_like(values)
        out[self.sample_index] = values
        return out

    def sites(self, values):
        """Restore the final site axis. A reflection is its own inverse."""
        return np.ascontiguousarray(np.asarray(values)[..., self.site_index])

    def alleles(self, values):
        """Restore 0/1 calls or ALT probabilities, preserving -1 and NaN."""
        a = np.asarray(values)
        return self.sites(np.where(self.flipped & (a >= 0), 1-a, a))


def _net_dosage(gl, weights):
    """Expected ALT dosage minus one under a uniform dosage prior.

    Integer ordering keys make exchanging alleles and reordering samples
    exact. The likelihoods themselves remain at full precision.
    """
    with np.errstate(under="ignore"):
        ref, het, alt = np.exp(gl).transpose(2, 0, 1)
        lean = (alt-ref) / ((ref+alt)+het)
    return np.rint(lean*weights[:, None]/_ROUNDING).astype(np.int64).sum(axis=0)


def _rank(keys):
    return np.lexsort(keys.reshape(len(keys), -1).T[::-1])


def _order(gl, bg, observed, direction, roles):
    """Lexicographic order of evidence rows, independent of sample names.

    In a fixed direction a distinguishing prefix certifies the whole
    ordering. Doubling tests fewer than three full widths even when every
    row ties. A direction tie needs both complete sorted readings.
    """
    n, width = observed.shape
    if not n or not width:
        return np.arange(n), 1
    step = direction or 1
    length = 1 if direction else width
    while True:
        section = slice(length) if step == 1 else slice(None, -length-1, -1)
        keys = np.empty((n, length, 7+len(roles)), np.int64)
        keys[..., 0] = observed[:, section]
        # Reserve the lowest key for impossible or extremely unlikely dosages.
        floor = np.iinfo(np.int64).min * _ROUNDING
        keys[..., 1:4] = np.rint(np.maximum(gl[:, section], floor) / _ROUNDING)
        keys[..., 4:7] = np.rint(bg[:, section] / _ROUNDING)
        for i, values in enumerate(roles, 7):
            keys[..., i] = np.rint(values[:, section] / _ROUNDING)
        rows = _rank(keys)
        if length == width:
            break
        ordered = keys[rows]
        if np.any(ordered[1:] != ordered[:-1], axis=(1, 2)).all():
            return rows, step
        length = min(2*length, width)
    if not direction:
        # A palindromic map and site totals may conceal unequal joint evidence.
        back = _rank(keys[:, ::-1])
        left = keys[rows].ravel()
        right = keys[back, ::-1].ravel()
        diff = np.flatnonzero(left != right)
        if len(diff) and left[diff[0]] > right[diff[0]]:
            return back, -1
    return rows, step


def prepare_block(block: LocalBlock, *, swapped=None):
    """Neutralize missing GLs, then co-orient samples, sites and dosage alleles.

    Supply swapped = REF > ALT where bases are available. This convention
    orders a balanced site without implying any biological preference. On
    bare controls with no nucleotide labels a balanced column may be
    reported in either equivalent naming. Neither key rounding nor sample
    ordering alters the likelihoods. The supplied arrays are never written.
    """
    observed = block.observed
    gl = np.array(block.log_gl, dtype=float, order="C", copy=True)
    gl[~observed] = 0.
    gl -= np.maximum(np.maximum(gl[..., 0], gl[..., 2]), gl[..., 1])[..., None]
    net = _net_dosage(gl, block.weights)
    balanced = net == 0
    # At high depth both homozygote probabilities can underflow while their
    # log odds are distinct. Withhold only on symmetry of the likelihoods.
    unoriented = np.isclose(gl[:, :, 0], gl[:, :, 2], rtol=0., atol=_ROUNDING).all(axis=0)
    flip = net > 0
    if swapped is not None:
        flip[balanced] = np.asarray(swapped)[balanced]
    bg = np.array(block.background, dtype=float, order="C", copy=True)
    for cube in (gl, bg):
        cube[:, flip] = cube[:, flip, ::-1]

    skew, rho = block.heterozygote_skew, block.persistence
    roles = ()
    if skew is not None:
        skew = np.where(observed, skew, 0.)
        skew[:, flip] *= -1.
    if skew is not None and rho is not None:
        # A physical edge joins successive observations. Its transfer
        # can sit on either side of a missing marker on reflection.
        # Only the product across that gap belongs to the two endpoints.
        incident = np.zeros_like(rho, order="C")
        at = np.flatnonzero(observed)
        if len(at) > 1:
            links = np.multiply.reduceat(rho.ravel()[1:at[-1]+1], at[:-1])
            links[np.diff(at // observed.shape[1]) != 0] = 0.
            incident.flat[at[:-1]] = links
            incident.flat[at[1:]] += links
        roles = skew, incident
        if unoriented.any():
            linked = _linked_marks(np.abs(skew) > _ROUNDING, rho)
            unoriented[linked.any(axis=0)] = False

    if block.precision is not None and block.precision.supported_pairs:
        roles += (np.broadcast_to(block.weights[:, None], observed.shape),)
    exposure = np.rint(block.weights/_ROUNDING).astype(np.int64) @ observed
    direction = _direction(block.gaps, exposure, np.abs(net))
    rows, step = _order(gl, bg, observed, direction, roles)
    sites = np.arange(observed.shape[1])[::step]
    if rho is not None:
        # A reflection reverses the L-1 intervening edges, not the L cells.
        rho = rho[rows]
        if step < 0:
            rho[:, 1:] = rho[:, :0:-1]
    block = replace(block, log_gl=gl[rows, ::step], background=bg[rows, ::step],
                    observed=observed[rows, ::step], gaps=np.ascontiguousarray(block.gaps[::step]),
                    heterozygote_skew=None if skew is None else skew[rows, ::step], persistence=rho,
                    depth=None if block.depth is None else block.depth[rows, ::step],
                    precision=block.precision_for(rows),
                    depth_weight=None if block.depth_weight is None else
                    np.ascontiguousarray(block.depth_weight[rows, ::step]),
                    molecules=None if block.molecules is None else block.molecules.subset(rows, step))
    return block, Presentation(rows, sites, flip[sites], balanced[sites],
                               unoriented[sites], block.observed.any(axis=1))
