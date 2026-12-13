"""Joint coverage of a supported parent and a disjunction of complements.

No candidate is itself an edge. The set is unordered. A unique leading
score cannot give a member a stronger assertion than the primary model.
"""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .competition import exposure
from .risk import RELEASE_ERROR, estimate


@kernel(overloads=OVERLOADS["second.profile"], cache=True, nogil=True)
def profile(raw, ends, child, anchor):
    """Residual raw-copy mismatches given a compatible anchor, per donor."""
    n = len(raw)
    coverage = np.zeros(n, np.int64)
    conflicts = np.zeros(n, np.int64)
    worst = np.zeros(n, np.int64)
    for j in range(n):
        if j == child or j == anchor:
            continue
        start = 0
        for end in ends:
            count = 0
            for i in range(start, end):
                x, y = raw[child, i]
                a, b = raw[anchor, i]
                u, v = raw[j, i]
                if min(x, y, a, b, u, v) < 0:
                    continue
                left = x == a or x == b
                right = y == a or y == b
                if not (left or right):
                    continue
                coverage[j] += 1
                if not ((left and (y == u or y == v)) or (right and (x == u or x == v))):
                    count += 1
            conflicts[j] += count
            worst[j] = max(worst[j], count)
            start = end
    return coverage, conflicts, worst


@kernel(overloads=OVERLOADS["second.feasible"], cache=True, nogil=True)
def feasible(edges, child, members):
    """Every single proposed complement must be consistent with the published graph."""
    n = len(edges)
    reached = np.zeros(n, np.bool_)
    reached[child] = True
    # Also check indirect descendants. Only tentative disjunctions
    # invoke this pass, and a row can enter the queue only once.
    queue = np.empty(n, np.int32)
    queue[0] = child
    start = 0
    stop = 1
    while start < stop:
        i = queue[start]
        start += 1
        for j in range(n):
            if not reached[j] and (edges[j, 0] == i or edges[j, 1] == i):
                if members[j]:
                    return False
                reached[j] = True
                queue[stop] = j
                stop += 1
    return True


@kernel(overloads=OVERLOADS["second.propose"], cache=True, nogil=True)
def propose(x, p, d, h, b, raw, ends, kind, edges):
    n = len(kind)
    members = np.zeros((n, n), np.bool_)
    scale = np.zeros(n)
    if n < 5 or not np.any(kind == 3):
        return members, scale
    private, unexplained, sharing, depth = exposure(x, p, d, h, b, raw, ends)
    pairs = np.sum(kind == 0) / n
    singles = np.sum(kind == 2) / n
    if pairs <= 0.0:
        return members, scale
    children = np.zeros(n, np.int64)
    for i in range(n):
        for j in edges[i]:
            if j >= 0:
                children[j] += 1
    # Evidence of unsampled intermediates in the selected panel. These
    # are development sensitivity scales, not estimates of kinship.
    background = (sharing / 0.105) ** 6 + (unexplained / 0.16) ** 4 + (private / 0.004) ** 2
    related = (sharing / 0.055) ** 4
    for c in range(n):
        if kind[c] != 3:
            continue
        a = edges[c, 0]
        cov, miss, off = profile(raw, ends, c, a)
        rank = np.full(n, 2.0)
        available = True
        for j in range(n):
            if j == c or j == a:
                continue
            if cov[j] == 0:
                available = False
                break
            rank[j] = (miss[j] + 0.5) / (cov[j] + 1.0)
        if not available:
            continue
        order = np.sort(rank)
        # A disjunction contains at least two alternatives, including every
        # tie at the boundary. Preserve competitors just as compatible as
        # the leader after one component's discordance is discounted.
        first, second, third = order[0], order[1], order[2]
        width = 0
        dispersed = 0.0
        count = b
        conflict = 0.0
        local = 0.0
        gap = 0.0
        corroborated = True
        for j in range(n):
            if j == c or j == a:
                continue
            if rank[j] <= second or (miss[j] - off[j] + 0.5) / (cov[j] + 1.0) <= first:
                members[c, j] = True
                width += 1
            if rank[j] == second:
                dispersed = max(dispersed, (miss[j] - off[j] + 0.5) / (cov[j] + 1.0))
            if rank[j] <= second and children[j] == 0:
                corroborated = False
            if rank[j] == first:
                count = min(count, cov[j])
                conflict = max(conflict, miss[j] / (1.0 + cov[j]))
                local = max(local, d[c, j, 1] / max(1, d[c, j, 0]))
                gap = max(gap, abs(depth[a] - depth[j]))
        if width >= n - 2 or not feasible(edges, c, members[c]):
            members[c, :] = False
            continue
        # Single joint rank. A missing parent, wrong anchor and a true
        # complement outside the proposed set are all failures in the fit.
        mass = -math.expm1(-((pairs / 0.2) ** 2))
        evidence = -math.expm1(-count / 160.0)
        strength = math.exp(-165.0 * conflict - 65.0 * local - 3.0 * unexplained)
        comparison = math.sqrt((-math.expm1(-10.0 * third)) * math.exp(-6.0 * second))
        # One missing parent and two related substitutes can fit almost
        # perfectly when the rest of the panel supplies little confirmation.
        context = math.exp(-6.0 * dispersed) / (1.0 + (0.16 / pairs) ** 4)
        # Relatives may jointly stand in for a missing parent. Discount
        # mismatched generations most where identical genotypes recur.
        # If all leading candidates already have named offspring elsewhere
        # and the runner's conflict is localized, that is evidence of a
        # genuine ambiguity. It can soften but never reverse the penalty.
        burden = (gap / 0.5) ** 4 * related / (1.0 + related) + (singles / 0.02) ** 2 + background
        if corroborated:
            contrast = max(0.0, second - dispersed) / (dispersed + 0.001)
            burden /= 1.0 + (contrast * math.exp(-120.0 * dispersed)) ** 2
        rank0 = mass * evidence * strength * comparison * context / (1.0 + (singles / 0.07) ** 2)
        scale[c] = rank0 * math.exp(-burden)
    return members, scale


@kernel(overloads=OVERLOADS["second.release"], cache=True, nogil=True)
def release(x, p, d, h, b, raw, ends, kind, edges, curve):
    members, score = propose(x, p, d, h, b, raw, ends, kind, edges)
    risk = estimate(score, curve)
    for i in range(len(kind)):
        if risk[i] > RELEASE_ERROR:
            members[i, :] = False
    return members, risk
