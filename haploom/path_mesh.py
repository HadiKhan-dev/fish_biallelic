"""Link all active distances between children of an assembly batch.

A transfer at a child's genetic center summarizes every observation,
including switches and the two read orders inside that child. For
proposal generation only, average over the incident read order. Fit
separate chains at each spacing. These chains share observations, so
the mesh can rank proposals but cannot contribute a term to the score
of a biological arrangement. That score uses the original signed grid.
"""

from math import ceil, exp, fsum, log, prod

import numpy as np

from . import path_beam, path_search, path_sum

# Half an expected redraw across skipped children. Let the final
# distance fade continuously rather than turning off a complete edge.
_SKIPPED_CHANGES = .5
# The same proposal regularization as the established endpoint search.
# Counts are expected homologues. Mix a uniform draw into each conditional
# to keep rare alternatives available in both directions.
_EDGE_COUNT = .1
_UNIFORM = .01
_FLOOR = exp(-10.)
_SWEEPS = 50
_TOLERANCE = 1.e-6


def _spread(a, distribution, redraw):
    """Integrate two independent draws over an interval in log space.

    Each index is retained with probability 1-redraw, otherwise
    redrawn from distribution. Leading axes are samples. The pair
    need not be symmetric before averaging the two read orders.
    """
    if redraw <= 0.:
        return a
    with np.errstate(divide="ignore"):
        base = np.log(distribution) + log(redraw)
        keep = np.log1p(-redraw)
    right = np.logaddexp.reduce(a + base, axis=2)
    z = np.logaddexp(a + keep, right[:, :, None])
    left = np.logaddexp.reduce(z + base[:, None], axis=1)
    return np.logaddexp(z + keep, left[:, None, :])


def _flank(grid, part, rows, a, p, facing_right, linear):
    """Signed evidence facing the midpoint, conditional on its pair at this end."""
    b = a + len(rows)
    end = b-1 if facing_right else a
    labels = rows[end-a]
    positions = grid.offsets[end] + labels[:, None]*(grid.rows[end]+1) + labels
    transfer = grid.transfer[part]
    entry = transfer[:, positions]
    incoming = backward = 0.
    if b-a > 1:
        raw, shifts, offsets = path_sum._tables(grid.transfer, grid.offsets, grid.basis, linear)
        centers = np.ascontiguousarray(shifts[part, a:b])
        incoming = path_sum.terminal(raw[part], offsets[a:b+1], rows, p, grid.reset[a:b-1],
                                     np.empty(len(entry)), left=facing_right, linear=linear, centers=centers)
        if facing_right:
            # The forward recursion includes the stationary pair at
            # the endpoint. The backward recursion already conditions on it.
            with np.errstate(divide="ignore", invalid="ignore"):
                lp = np.log(p)
                incoming -= lp[:, None]
                incoming -= lp
            incoming[:, p <= 0., :] = incoming[:, :, p <= 0.] = -np.inf
        else:
            backward = incoming.swapaxes(1, 2)
    if facing_right:
        return path_search._through(incoming, entry)
    return np.logaddexp(incoming + entry[..., 0], backward + entry[..., 1])


def proxy(grid, child, centers, work=map):
    """Likelihood of each named pair at the midpoint of a child.

    centers are bin-center Morgans on the complete grid. Insert a latent
    state at the midpoint and split its adjacent transition by distance.
    Reversibility of the retain/redraw law gives the same propagation on
    either side. Multiply the sides conditional on the *same* read role
    before averaging. A single-bin child has only one incident factor.
    """
    a = int(grid.spans[child.lo, 0])
    b = int(grid.spans[child.hi-1, 1])
    joint = np.ascontiguousarray(np.column_stack((child.paths, grid.rows[a:b])), dtype=np.int64)
    p = np.r_[(1.-grid.mass)*child.frequency, grid.mass]
    unknown = np.zeros_like(p)
    unknown[-1] = 1.
    n, k = len(grid.pair), len(child.frequency)
    result = np.empty((n, k, k))
    mid = .5*(centers[a]+centers[b-1])
    split = max(1, min(b-a-1, int(np.searchsorted(centers[a:b], mid))))
    with np.errstate(divide="ignore"):
        linear = bool(np.log(p).min() >= grid.log_floor)
    # One bounded pair tile per lane. Each tile carries both read orders.
    lanes = getattr(work, "workers", 1)
    tile = max(1, min((1 << 16)//(k+1)**2, (n+lanes-1)//lanes))

    def project(start):
        part = slice(start, min(n, start+tile))
        raw = _flank(grid, part, joint[:split], a, p, True, linear)
        if b-a > 1:
            right = _flank(grid, part, joint[split:], a+split, p, False, linear)
            left_span = max(0., mid-centers[a+split-1])
            right_span = max(0., centers[a+split]-mid)
            raw = _spread(raw, p, -np.expm1(-path_search.REDRAWS_PER_MORGAN*left_span))
            raw += _spread(right, p, -np.expm1(-path_search.REDRAWS_PER_MORGAN*right_span))
        raw = _spread(raw, unknown, grid.mass)[:, :k, :k]
        paired = np.logaddexp(raw, raw.swapaxes(1, 2))
        paired -= paired.max(axis=(1, 2), keepdims=True)
        np.exp(paired, out=result[part])

    for _ in work(project, range(0, n, tile)):
        pass
    return result


def _normalize(count):
    """Geometric mean of the two regularized conditional directions."""
    def conditional(x):
        p = x + _EDGE_COUNT
        p /= p.sum(1, keepdims=True)
        np.maximum(p, _FLOOR, out=p)
        return (1.-_UNIFORM)*p/p.sum(1, keepdims=True) + _UNIFORM/p.shape[1]

    return np.sqrt(conditional(count)*conditional(count.T).T)


def _step(source, bridge, target):
    # All transitions are strictly positive. Center to maximum one
    # after every emission, including uninformative children.
    q = (bridge.T @ source @ bridge)*target
    q /= q.max(axis=(1, 2), keepdims=True)
    return q


def _counts(a, w, b):
    """Posterior copies crossing each edge of a pair chain.

    A and B are symmetric messages. The normalizer is the inner product
    of W with A W B. Its log derivative in log W counts both homologues.
    """
    z = (a @ w @ b)*w
    z *= 2./z.sum(axis=(1, 2), keepdims=True)
    return z.sum(0)


def _expectation(evidence, weights):
    left = [evidence[0]]
    for bridge, sample in zip(weights, evidence[1:-1]):
        left.append(_step(left[-1], bridge, sample))
    right = evidence[-1]
    out = [None]*len(weights)
    for i in range(len(weights)-1, -1, -1):
        out[i] = _counts(left[i], weights[i], right)
        if i:
            right = _step(right, weights[i].T, evidence[i])
    return out


def _fit(evidence):
    """Iterate one residue class at one spacing and retain its residual."""
    sizes = [t.shape[1] for t in evidence]
    weights = [np.full((x, y), 1./np.sqrt(x*y)) for x, y in zip(sizes, sizes[1:])]
    for sweep in range(1, _SWEEPS+1):
        update = [_normalize(t) for t in _expectation(evidence, weights)]
        residual = max(float(np.max(np.abs(a-b))) for a, b in zip(update, weights, strict=True))
        weights = update
        if residual <= _TOLERANCE:
            break
    return weights, sweep, residual


def affinities(evidence, horizon, work=map):
    """Every gap supplies a disjoint family of chains on the same observations."""
    count = len(evidence)
    reach = count-1 if horizon is None else min(count-1, ceil(horizon))

    def chain(key):
        gap, start = key
        sequence = evidence[start::gap]
        return key, _fit(sequence)

    todo = [(g, r) for g in range(1, reach+1) for r in range(min(g, count-g))]
    edges = {}
    sweeps = []
    for (g, r), (links, count_fit, residual) in work(chain, todo):
        for i, table in enumerate(links):
            first = r+i*g
            edges[first, first+g] = np.log(table)
        sweeps.append((g, r, count_fit, residual))
    return edges, sweeps


def mesh(grid, children, centers, level, samples, work=map):
    """Return the conditional endpoint archive inputs and the seed likelihoods.

    A child remains represented by its original path through all its bins.
    Its center message is temporary and owned by this batch. Only bridging
    samples inform the link scores. The acceptance fit sees every sample.
    """
    times, spans = [], []
    for child in children:
        start, stop = grid.spans[child.lo, 0], grid.spans[child.hi-1, 1]
        times.append(.5*(centers[start]+centers[stop-1]))
        spans.append(centers[stop-1]-centers[start])
    switches = path_search.REDRAWS_PER_MORGAN * fsum(spans)/len(spans)
    horizon = max(1., _SKIPPED_CHANGES/switches) if level > 1 and switches > 0. else None
    vectors = []
    for child in children:
        value = proxy(grid, child, centers, work)
        if len(samples) != len(value):
            value = value[samples]
        vectors.append(value)
    edges, sweeps = affinities(vectors, horizon, work)

    # For the initial roster only, condition all children on the same
    # pair of paths at the batch center. This star approximation discounts
    # distant observations. Full scoring uses the ordered redraw chain.
    center = .5*(times[0]+times[-1])
    for likelihood, child, t in zip(vectors, children, times, strict=True):
        keep = exp(-path_search.REDRAWS_PER_MORGAN*abs(center-t))
        marginal = likelihood @ child.frequency
        total = marginal @ child.frequency
        likelihood *= keep*keep
        likelihood += ((1.-keep)*keep*marginal)[:, :, None]
        likelihood += ((1.-keep)*keep*marginal)[:, None, :]
        likelihood += ((1.-keep)**2*total)[:, None, None]
        likelihood /= likelihood.max((1, 2), keepdims=True)
    details = dict(horizon=horizon, edges=len(edges), iterations=sum(t[2] for t in sweeps),
                   unconverged=sum(t[3] > _TOLERANCE for t in sweeps),
                   residual=max((t[3] for t in sweeps), default=0.), informative=len(samples))
    return vectors, edges, horizon, details


class LargerMesh(MemoryError):
    """Bytes required by one batch, independently of its fitted founder count."""


def _frontier(widths, quota, overrides):
    limits = [int(k)*quota for k in widths]
    for (column, _), value in (overrides or {}).items():
        limits[column] += value-quota
    return min(max(limits), prod(map(int, widths)))


def workspace(samples, widths, quota=path_beam.OPENING, overrides=None, *, paths=None):
    """Peak extra bytes before the beam or, given its actual size, the roster.

    Includes child evidence, link matrices and archive metadata. The
    ordered map charges each working lane separately. Release all beam
    and roster temporaries before allocating a complete signed fit.
    """
    d, r, names = len(widths), int(max(widths)), sum(map(int, widths))
    pairs = sum(int(k)**2 for k in widths)
    # One conditional pair table per child and an outgoing sample gather.
    # Two directions of the edge tables plus the weighted mesh and counts.
    common = 8*samples*(pairs+r*r) + 32*names**2 + 4096*names + (64 << 10)
    if paths is None:
        # Two walks, each saving a terminal and one revisit per child.
        # Stack, sort, deduplicate and order by score before publication.
        rows = 2*(d+1)*_frontier(widths, quota, overrides)
        return common + (40*d+64)*rows
    # No stack survives. Screen the unique words in two N by P arrays.
    # Only the selected roster is needed for the final frequency update.
    step = min(paths, names)
    cells = samples*max(2*paths+r+8, 3*step+8)
    return common + 8*cells + (8*d+136)*paths + 32*d*step


def initial(samples, children, room):
    """Optional target at the opening quota, never a resource-dependent search limit."""
    from .path_levels import _FAN_IN

    d = min(children, _FAN_IN)
    if d < 2:
        return 0
    widths = (room,)*d
    paths = min(room**d, 2*(d+1)*path_beam.OPENING*room)
    return max(workspace(samples, widths), workspace(samples, widths, paths=paths))


def require(grid, widths, quota=path_beam.OPENING, overrides=None, *, paths=None):
    """Check the next allocation before creating it. An outer team must drain first."""
    if grid.mesh_limit is not None:
        needed = workspace(len(grid.pair), widths, quota, overrides, paths=paths)
        if needed > grid.mesh_limit:
            raise LargerMesh(needed)
