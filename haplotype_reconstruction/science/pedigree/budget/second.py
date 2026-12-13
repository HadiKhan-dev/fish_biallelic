"""Joint coverage of a supported parent and a disjunction of complements.

No candidate is itself an edge. The set is unordered. A unique leading
score cannot give a member a stronger assertion than the primary model.
"""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .competition import exposure
from .parameters import D_INCOMPATIBLE, D_KNOWN, SET_UNEXPLAINED_SCALE, SET_UNEXPLAINED_WEIGHT
from .risk import RELEASE_ERROR, estimate


@kernel(overloads=OVERLOADS["second.profile"], cache=True, nogil=True)
def profile(raw, ends, child, anchor):
    """Residual raw-copy mismatches given a compatible anchor, per donor."""
    n = len(raw)
    coverage = np.zeros(n, np.int64)
    conflicts = np.zeros(n, np.int64)
    worst = np.zeros(n, np.int64)
    worst_cov = np.zeros(n, np.int64)
    for j in range(n):
        if j == child or j == anchor:
            continue
        cov_j = 0
        conf_j = 0
        worst_j = 0
        worst_cov_j = 0
        start = 0
        for end in ends:
            comp_cov = 0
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
                comp_cov += 1
                if not ((left and (y == u or y == v)) or (right and (x == u or x == v))):
                    count += 1
            cov_j += comp_cov
            conf_j += count
            if count > worst_j or (count == worst_j and count > 0 and comp_cov > worst_cov_j):
                worst_j = count
                worst_cov_j = comp_cov
            start = end
        coverage[j] = cov_j
        conflicts[j] = conf_j
        worst[j] = worst_j
        worst_cov[j] = worst_cov_j
    return coverage, conflicts, worst, worst_cov


@kernel(overloads=OVERLOADS["second._profile_par"], cache=True, nogil=True, parallel=True)
def _profile_par(raw, ends, child, anchor):
    """Parallel per-donor variant of profile() for small kind==3 target counts."""
    n = len(raw)
    coverage = np.zeros(n, np.int64)
    conflicts = np.zeros(n, np.int64)
    worst = np.zeros(n, np.int64)
    worst_cov = np.zeros(n, np.int64)
    for j in prange(n):
        if j == child or j == anchor:
            continue
        cov_j = 0
        conf_j = 0
        worst_j = 0
        worst_cov_j = 0
        start = 0
        for end in ends:
            comp_cov = 0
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
                comp_cov += 1
                if not ((left and (y == u or y == v)) or (right and (x == u or x == v))):
                    count += 1
            cov_j += comp_cov
            conf_j += count
            if count > worst_j or (count == worst_j and count > 0 and comp_cov > worst_cov_j):
                worst_j = count
                worst_cov_j = comp_cov
            start = end
        coverage[j] = cov_j
        conflicts[j] = conf_j
        worst[j] = worst_j
        worst_cov[j] = worst_cov_j
    return coverage, conflicts, worst, worst_cov


@kernel(overloads=OVERLOADS["second.feasible"], cache=True, nogil=True)
def feasible(edges, child, members):
    """Every single proposed complement must be consistent with the published graph."""
    if members[child]:
        return False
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


@kernel(overloads=OVERLOADS["second._feasible_csr"], cache=True, nogil=True)
def _feasible_csr(child_off, child_idx, child, members):
    """O(|descendants(child)|) BFS equivalence to feasible() using prebuilt CSR children."""
    if members[child]:
        return False
    n = len(members)
    reached = np.zeros(n, np.bool_)
    reached[child] = True
    queue = np.empty(n, np.int32)
    queue[0] = child
    start = 0
    stop = 1
    while start < stop:
        i = queue[start]
        start += 1
        for pos in range(child_off[i], child_off[i + 1]):
            j = child_idx[pos]
            if not reached[j]:
                if members[j]:
                    return False
                reached[j] = True
                queue[stop] = j
                stop += 1
    return True


@kernel(overloads=OVERLOADS["second._score_target"], cache=True, nogil=True)
def _score_target(
    c,
    a,
    d,
    b,
    n_comp,
    children,
    child_off,
    child_idx,
    depth,
    pairs,
    singles,
    unexplained,
    background,
    related,
    members,
    scale,
    cov,
    miss,
    off,
    worst_cov,
):
    n = len(scale)
    descendant = np.zeros(n, np.bool_)
    descendant[c] = True
    queue = np.empty(n, np.int32)
    queue[0] = c
    qstart = 0
    qstop = 1
    while qstart < qstop:
        u = queue[qstart]
        qstart += 1
        for pos in range(child_off[u], child_off[u + 1]):
            ch = child_idx[pos]
            if not descendant[ch]:
                descendant[ch] = True
                queue[qstop] = ch
                qstop += 1
    rank = np.full(n, 2.0)
    available = True
    eligible = 0
    for j in range(n):
        if j == c or j == a or descendant[j]:
            continue
        if cov[j] == 0:
            available = False
            break
        rank[j] = (miss[j] + 0.5) / (cov[j] + 1.0)
        eligible += 1
    if not available or eligible < 3:
        return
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
        if j == c or j == a or descendant[j]:
            continue
        rem_cov = cov[j] - worst_cov[j]
        can_drop = n_comp > 1 and rem_cov > 0
        loco = (miss[j] - off[j] + 0.5) / (rem_cov + 1.0) if can_drop else rank[j]
        # Coverage-matched localized-error rescue: compare discounted mismatches on the full
        # denominator only when at least half of coverage survives the dropped component, so a
        # true parent with 1 erroneous chromosome still ties a 0-mismatch leader without letting
        # a mostly discordant / 1-bin-left decoy slip in.
        loco_matched = (miss[j] - off[j] + 0.5) / (cov[j] + 1.0)
        if rank[j] <= second or (can_drop and rem_cov * 2 >= cov[j] and loco_matched <= first):
            members[c, j] = True
            width += 1
        if rank[j] == second:
            dispersed = max(dispersed, loco)
        if rank[j] <= second and children[j] == 0:
            corroborated = False
        if rank[j] == first:
            count = min(count, cov[j])
            conflict = max(conflict, miss[j] / (1.0 + cov[j]))
            local = max(local, d[c, j, D_INCOMPATIBLE] / d[c, j, D_KNOWN] if d[c, j, D_KNOWN] > 0 else 1.0)
            gap = max(gap, abs(depth[a] - depth[j]))
    if width >= eligible or not _feasible_csr(child_off, child_idx, c, members[c]):
        members[c, :] = False
        return
    # Single joint rank. A missing parent, wrong anchor and a true
    # complement outside the proposed set are all failures in the fit.
    mass = -math.expm1(-((pairs / 0.2) ** 2))
    evidence = -math.expm1(-count / 160.0)
    strength = math.exp(-165.0 * conflict - 65.0 * local - SET_UNEXPLAINED_WEIGHT * unexplained)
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


@kernel(overloads=OVERLOADS["second._propose_batch_par"], cache=True, nogil=True, parallel=True)
def _propose_batch_par(
    targets,
    d,
    b,
    raw,
    ends,
    edges,
    children,
    child_off,
    child_idx,
    depth,
    pairs,
    singles,
    unexplained,
    background,
    related,
    members,
    scale,
):
    n_comp = len(ends)
    for idx in prange(len(targets)):
        c = targets[idx]
        a = edges[c, 0]
        cov, miss, off, worst_cov = profile(raw, ends, c, a)
        _score_target(
            c,
            a,
            d,
            b,
            n_comp,
            children,
            child_off,
            child_idx,
            depth,
            pairs,
            singles,
            unexplained,
            background,
            related,
            members,
            scale,
            cov,
            miss,
            off,
            worst_cov,
        )


@kernel(overloads=OVERLOADS["second._propose_core"], cache=True, nogil=True)
def _propose_core(d, b, raw, ends, kind, edges, exposures):
    n = len(kind)
    members = np.zeros((n, n), np.bool_)
    scale = np.zeros(n)
    if n < 5:
        return members, scale
    m_targets = 0
    for c in range(n):
        if kind[c] == 3:
            m_targets += 1
    if m_targets == 0:
        return members, scale
    private, unexplained, sharing, depth = exposures
    pairs = np.sum(kind == 0) / n
    singles = np.sum(kind == 2) / n
    if pairs <= 0.0:
        return members, scale
    children = np.zeros(n, np.int64)
    child_deg = np.zeros(n, np.int32)
    for i in range(n):
        p0 = edges[i, 0]
        p1 = edges[i, 1]
        if p0 >= 0:
            children[p0] += 1
            child_deg[p0] += 1
        if p1 >= 0:
            children[p1] += 1
            child_deg[p1] += 1
    child_off = np.zeros(n + 1, np.int32)
    for i in range(n):
        child_off[i + 1] = child_off[i] + child_deg[i]
    child_idx = np.empty(child_off[n], np.int32)
    cursor = child_off[:-1].copy()
    for i in range(n):
        p0 = edges[i, 0]
        p1 = edges[i, 1]
        if p0 >= 0:
            child_idx[cursor[p0]] = i
            cursor[p0] += 1
        if p1 >= 0:
            child_idx[cursor[p1]] = i
            cursor[p1] += 1
    targets = np.empty(m_targets, np.int64)
    pos = 0
    for c in range(n):
        if kind[c] == 3:
            targets[pos] = c
            pos += 1
    # Evidence of unsampled intermediates in the selected panel. These
    # are development sensitivity scales, not estimates of kinship.
    background = (sharing / 0.105) ** 6 + (unexplained / SET_UNEXPLAINED_SCALE) ** 4 + (private / 0.004) ** 2
    related = (sharing / 0.055) ** 4
    n_comp = len(ends)
    if m_targets >= 16:
        _propose_batch_par(
            targets,
            d,
            b,
            raw,
            ends,
            edges,
            children,
            child_off,
            child_idx,
            depth,
            pairs,
            singles,
            unexplained,
            background,
            related,
            members,
            scale,
        )
    else:
        for idx in range(m_targets):
            c = targets[idx]
            a = edges[c, 0]
            cov, miss, off, worst_cov = _profile_par(raw, ends, c, a)
            _score_target(
                c,
                a,
                d,
                b,
                n_comp,
                children,
                child_off,
                child_idx,
                depth,
                pairs,
                singles,
                unexplained,
                background,
                related,
                members,
                scale,
                cov,
                miss,
                off,
                worst_cov,
            )
    return members, scale


@kernel(overloads=OVERLOADS["second.propose"], cache=True, nogil=True)
def propose(x, p, d, h, b, raw, ends, kind, edges, exposures=None):
    n = len(kind)
    if n < 5 or not np.any(kind == 3):
        return np.zeros((n, n), np.bool_), np.zeros(n)
    if exposures is None:
        exp = exposure(x, p, d, h, b, raw, ends)
    else:
        exp = exposures
    return _propose_core(d, b, raw, ends, kind, edges, exp)


@kernel(overloads=OVERLOADS["second.release"], cache=True, nogil=True)
def release(x, p, d, h, b, raw, ends, kind, edges, curve, exposures=None):
    members, score = propose(x, p, d, h, b, raw, ends, kind, edges, exposures)
    risk = estimate(score, curve)
    for i in range(len(kind)):
        if risk[i] > RELEASE_ERROR:
            members[i, :] = False
    return members, risk
