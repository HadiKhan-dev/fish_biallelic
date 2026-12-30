"""Conditional discordance of flanking information shared at one site.

Condition on one fitted pilot. Compare its isolated dosage prediction
with and without evidence beyond the block and physical read reach.
Call these likelihoods M and M₀. Erasing the link with probability e
gives (1−e) M + e M₀. Both terms use exactly the same alleles and
unknown-copy law. At a site use either e=0 or a common arcsine-
distributed e. Fit the incidence once. Omit each library's own
factor from the update for its site.

The pilot and the incidence are fitted on this cohort. This is a
conditional calibration of the copying score. It supplies no independent
read support, site filter or claim about the cause of the discordance.
"""

from math import asin, cos, exp, log, log1p, pi, sin, sqrt

import numpy as np
from numba import njit

from . import local, path_data
from .local_release import _failure_rate, _ROUNDING, redraw_share
from .read_dependence import _view

# Under e=sin(angle)^2 the arcsine measure is uniform. Forty-eight
# Legendre points on the occupied interval agree with exact moments
# within 1e-9 even on the concentrated 10,000-library controls.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(48)
_NODES = .5*(_NODES + 1.)
_WEIGHTS = .5*_WEIGHTS


@njit
def _density(a, b, keep, redraw):
    """Compensate for long products close to the mode."""
    value = error = 0.
    for i in range(len(a)):
        term = log(keep*a[i] + redraw*b[i]) - error
        updated = value + term
        error = (updated-value) - term
        value = updated
    return value


@njit
def _limits(a, b):
    """Bracket all one-library deletions with one concave log likelihood.

    At distance at least d=1/(N+1) from both endpoints, eliminating
    any one factor can increase the scaled product at most 1/d times.
    On the omitted tail the remaining product is at most another
    factor exp(1) larger than at the cut, by concavity (or the
    corresponding endpoint product bound). The integral has at least
    order d times the peak mass. Cutting 32-2 log d nats below a
    lower bound to the peak loses less than 2e-13 relatively.
    """
    left, right = 0., 1.
    # One binary64 mantissa suffices. A tangent supplies an upper
    # bound on the gain from continuing toward either endpoint.
    for _ in range(53):
        t = .5*(left+right)
        if t <= left or t >= right:
            t = left if right >= 1. else right
            break
        slope = 0.
        for i in range(len(a)):
            slope += (b[i]-a[i])/((1.-t)*a[i]+t*b[i])
        if slope > 0.:
            if (1.-t)*slope <= 1.:
                break
            left = t
        else:
            if -t*slope <= 1.:
                break
            right = t

    d = 1./(len(a)+1.)
    floor = _density(a, b, 1.-t, t) - 32. + 2.*log(d)
    lower, upper = 0., 1.
    for side in range(2):
        outside, inside = float(side), t
        for _ in range(53):
            u = .5*(outside+inside)
            if not 0. < u < 1.:
                break
            if _density(a, b, 1.-u, u) < floor:
                outside = u
            else:
                inside = u
            # A loose upper bracket suffices for quadrature.
            if abs(outside-t) <= 1.125*abs(inside-t):
                break
        if d <= outside <= 1.-d:
            if side:
                upper = outside
            else:
                lower = outside
    return asin(sqrt(lower)), asin(sqrt(upper))


@njit(cache=True, nogil=True)
def _integrate(values, factors, incidence):
    """First return one log ratio per marker, then replace x by E[e | others].

    Both passes stream the same scaled quadrature. Extra storage is
    linear in libraries per worker, with no node axis per library.
    """
    n = values.shape[1]
    a, b, prefix = np.empty(n), np.empty(n), np.empty(n)
    keep, redraw, mass = np.empty_like(_NODES), np.empty_like(_NODES), np.empty_like(_NODES)
    prior = log(incidence)-log1p(-incidence) if 0. < incidence < 1. else 0.
    for s in range(len(values)):
        total = 0.
        for i in range(n):
            # Divide each factor by max(x,1). The positive quadrature
            # factors remain finite even if one clean prediction is zero.
            x = values[s, i]
            a[i], b[i] = exp(min(x, 0.)), exp(min(-x, 0.))
            prefix[i] = total
            total += min(x, 0.)
        lo, hi = _limits(a, b)
        peak = -np.inf
        for j in range(len(mass)):
            theta = lo + _NODES[j]*(hi-lo)
            u, v = sin(theta)**2, cos(theta)**2
            if u < v:
                v = 1.-u
            else:
                u = 1.-v
            keep[j], redraw[j] = v, u
            mass[j] = _density(a, b, v, u)
            peak = max(peak, mass[j])
        scale = 0.
        for j in range(len(mass)):
            mass[j] = _WEIGHTS[j]*exp(mass[j]-peak)
            scale += mass[j]
        offset = peak + log(2.*(hi-lo)/pi)
        if factors.size:
            factors[s] = log(scale) + offset - total
            continue

        # Interior nodes have positive denominators. The clean atom
        # uses exclusive sums, including when one term is -infinity.
        suffix = 0.
        for i in range(n-1, -1, -1):
            z = first = 0.
            for j in range(len(mass)):
                w = mass[j]/(keep[j]*a[i]+redraw[j]*b[i])
                z += w
                first += redraw[j]*w
            odds = log(z) + offset - (prefix[i]+suffix)
            suffix += min(values[s, i], 0.)
            post = incidence
            if 0. < incidence < 1.:
                t = odds + prior
                u = exp(-abs(t))
                post = (1. if t >= 0. else u)/(1.+u)
            values[s, i] = post*(first/z)


def _rates(log_ratio, map_work=map):
    """Consume a site × library working matrix. Return incidence and cell means."""
    rows, n = log_ratio.shape
    # Work in marker tiles of roughly 8,192 cells. Keep all libraries
    # for a marker on one worker for both sides of the reduction.
    step = max(1, 8192//max(1, n))
    starts = range(0, rows, step)
    factors = np.empty(rows)
    empty = np.empty(0)

    def estimate(start):
        part = slice(start, start+step)
        _integrate(log_ratio[part], factors[part], 0.)

    def omit(start):
        _integrate(log_ratio[start:start+step], empty, incidence)

    for _ in map_work(estimate, starts):
        pass
    # Neutral markers have zero gradient for all incidences.
    incidence = _failure_rate(factors[np.abs(factors) > _ROUNDING])
    if incidence > 0.:
        for _ in map_work(omit, starts):
            pass
    else:
        log_ratio.fill(0.)
    return incidence, log_ratio


@njit
def _dosage(q, basis, single):
    """Contract a pair law once, leaving the library-specific partner open."""
    k = len(single)
    ref = alt = het = only_ref = only_alt = 0.
    for i in range(k):
        z = q[k, i] + q[i, k]
        only_ref += z*(1.-single[i])
        only_alt += z*single[i]
        for j in range(i+1):
            p = q[i, j] if i == j else q[i, j] + q[j, i]
            ref += p*basis[i, j, 0]
            het += p*basis[i, j, 1]
            alt += p*basis[i, j, 2]
    return ref, het, alt, only_ref, only_alt, q[k, k]


@njit
def _predict(weights, background, ratio):
    """Both unknown copies give unit likelihood on the cohort scale."""
    ref, het, alt, only_ref, only_alt, unknown = weights
    x, y, z = background
    r, a = x+.5*y, z+.5*y
    ref += only_ref*r
    alt += only_alt*a
    het += only_ref*a + only_alt*r
    f, h, u = ratio
    homo = np.logaddexp(log(ref)+f, log(alt)+u)
    return np.logaddexp(np.logaddexp(homo, log(het)+h), log(unknown))


@njit(cache=True, nogil=True)
def _forecast(ratio, background, observed, cavity, prior, labels, sites,
              alleles, groups, failure, result, baseline):
    """Log M/M₀ on the component and log M₀/cohort on the original axis.

    Project both pair laws through the same local rows, including
    repeated labels. Marginalize read order at the isolated site.
    """
    k = len(labels)
    basis = np.empty((k, k, 3))
    single = np.empty(k)
    for t, site in enumerate(sites):
        share = redraw_share(failure[t], alleles.shape[1])
        # For two named labels the cohort distribution is immaterial.
        for g in range(3):
            dose = (0. if g == 0 else -np.inf, 0. if g == 1 else -np.inf, 0. if g == 2 else -np.inf)
            law = path_data.site_evidence(dose, (.25, .5, .25), share, 0., True)
            for i in range(k):
                for j in range(i+1):
                    basis[i, j, g] = path_data.pair_terms(
                        law, alleles[t], groups[t], labels[i], labels[j], True)[0]
        for i in range(k):
            single[i] = (1.-share)*alleles[t, labels[i], 3] + .5*share

        stationary = _dosage(prior, basis, single)
        for n in range(len(cavity)):
            if not observed[n, site]:
                result[t, n] = 0.
                baseline[n, site] = -np.inf  # no adjustment to a missing cell
                continue
            bg, gl = background[n, site], ratio[n, site]
            base = _predict(stationary, bg, gl)
            linked = _predict(_dosage(cavity[n], basis, single), bg, gl)
            baseline[n, site] = base
            # A positive unexplained mass m gives M₀/cohort ≥ m².
            # At zero mass an impossible pilot can support neither law.
            result[t, n] = linked-base if base > -np.inf else 0.


def _link_rates(data, blocks, grid, sites):
    """O(N L K²) work. Each worker retains only one block's allele table."""
    from .path_refit import _guards

    guards = _guards(data.bp[sites], data.reach_bp, grid)
    panel = grid.initial
    cavity = grid.messages(panel, spans=grid.spans, guards=guards).cavity
    ratio = _view(data.log_ratio, np.float64)
    bg = _view(data.background, np.float64)
    seen = _view(data.observed, np.bool_)
    values = np.empty((len(sites), len(bg)))
    draw = grid.args(panel.paths, panel.frequency)[3]
    prior = _view(np.outer(draw, draw), np.float64)
    # Only this component's sites are written. Reuse the final rate
    # buffer to retain log M₀/cohort until the integrated fit finishes.
    baseline = data.adjusted.marker_rate

    def tasks():
        for block, (a, b) in zip(blocks, grid.spans, strict=True):
            p, groups, failure = path_data.site_alleles(block.selected)
            start = grid.starts[a]
            for j in range(a, b):
                lo = grid.starts[j]
                hi = grid.starts[j+1] if j+1 < b else start+len(block.indices)
                local = slice(lo-start, hi-start)
                yield j, slice(lo, hi), p[local], groups[local], failure[local]

    def predict(job):
        j, part, p, groups, failure = job
        pair = _view(cavity[:, j], np.float64)
        _forecast(ratio, bg, seen, pair, prior,
                  _view(panel.paths[j], np.int64), _view(sites[part], np.int64),
                  p, groups, failure, values[part], baseline)

    for _ in grid.map_work(predict, tasks()):
        pass
    del cavity
    incidence, rates = _rates(values, grid.map_work)
    step = max(1, 8192//len(bg))

    def scale(start):
        # In cohort-centered units let a = M₀/cohort. Divide the marked
        # likelihood by 1-e+e a, common to every candidate and read order.
        # The resulting coefficient r = e a/(1-e+e a) works in the same
        # centered redraw as the ordinary outlier. Only e is a fitted rate.
        part = slice(start, start+step)
        e = rates[part]
        index = sites[part]
        with np.errstate(divide="ignore"):
            redraw = np.log(e) + baseline[:, index].T
            e[:] = np.exp(redraw - np.logaddexp(np.log1p(-e), redraw))
        baseline[:, index] = e.T

    for _ in grid.map_work(scale, range(0, len(sites), step)):
        pass
    return incidence, rates


def calibrate(data, blocks, grid, sites):
    """Fit once after re-selection has had a chance to repair the proposals."""
    work = grid.map_work
    incidence, extra = _link_rates(data, blocks, grid, sites)
    summary = dict(operation="marker calibration", incidence=float(incidence), sites=len(sites),
                   mean_extra=float(extra.mean()), max_extra=float(extra.max()))
    if incidence <= 0.:
        return data, summary

    # Components own disjoint columns. Reuse one chromosome buffer
    # instead of making a full copy for every disconnected island.
    adjusted = data.adjusted
    step = max(1, 8192//len(data.observed))

    def apply(first):
        tile = slice(first, first+step)
        index = sites[tile]
        rate = extra[tile].T
        ratio, skew = local._redraw(data.log_ratio[:, index], 0., rate, data.heterozygote_skew[:, index])
        adjusted.log_ratio[:, index] = ratio
        adjusted.heterozygote_skew[:, index] = skew

    for _ in work(apply, range(0, len(sites), step)):
        pass
    return adjusted, summary
