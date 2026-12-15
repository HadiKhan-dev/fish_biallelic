"""Joint coverage of a supported parent and a disjunction of complements.

No candidate is itself an edge. The set is unordered. A unique leading
score cannot give a member a stronger assertion than the primary model.
"""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .cluster import signatures
from .directional import error_rates
from .graph_release import RELEASE_ERROR, estimate, exposure_from_tables, paths
from .parameters import (
    D_INCOMPATIBLE,
    D_KNOWN,
)
from .parameters import (
    SET_UNEXPLAINED_SCALE as SET_UNEXPLAINED_SCALE,
)
from .parameters import (
    SET_UNEXPLAINED_WEIGHT as SET_UNEXPLAINED_WEIGHT,
)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _build_raw_rle(raw, ends):
    """Per-sample canonicalized raw RLE within component boundaries."""
    n = len(raw)
    run_off = np.zeros(n + 1, np.int32)
    for i in range(n):
        cnt = 0
        lo = 0
        for hi in ends:
            if hi <= lo:
                lo = hi
                continue
            pa = np.int16(-2)
            pb = np.int16(-2)
            for k in range(lo, hi):
                a = raw[i, k, 0]
                c0 = raw[i, k, 1]
                if a < 0 or c0 < 0:
                    sa = np.int16(-1)
                    sb = np.int16(-1)
                elif a <= c0:
                    sa = a
                    sb = c0
                else:
                    sa = c0
                    sb = a
                if k == lo or sa != pa or sb != pb:
                    cnt += 1
                    pa = sa
                    pb = sb
            lo = hi
        run_off[i + 1] = run_off[i] + cnt
    tot = run_off[n]
    r_end = np.empty(tot, np.int32)
    r_comp = np.empty(tot, np.int32)
    r_a = np.empty(tot, np.int16)
    r_b = np.empty(tot, np.int16)
    for i in range(n):
        pos = run_off[i] - 1
        lo = 0
        for cid in range(len(ends)):
            hi = ends[cid]
            if hi <= lo:
                lo = hi
                continue
            pa = np.int16(-2)
            pb = np.int16(-2)
            for k in range(lo, hi):
                a = raw[i, k, 0]
                c0 = raw[i, k, 1]
                if a < 0 or c0 < 0:
                    sa = np.int16(-1)
                    sb = np.int16(-1)
                elif a <= c0:
                    sa = a
                    sb = c0
                else:
                    sa = c0
                    sb = a
                if k == lo or sa != pa or sb != pb:
                    pos += 1
                    r_comp[pos] = cid
                    r_a[pos] = sa
                    r_b[pos] = sb
                    pa = sa
                    pb = sb
                r_end[pos] = k + 1
            lo = hi
    return run_off, r_end, r_comp, r_a, r_b


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _merge_child_anchor(run_off, r_end, r_comp, r_a, r_b, child, anchor, b):
    """Pre-merge (child, anchor) RLE streams into compatible segments with required complement allele(s)."""
    n = len(run_off) - 1
    if child < 0 or anchor < 0 or child >= n or anchor >= n:
        return (
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            np.empty(0, np.int16),
            np.empty(0, np.int16),
            0,
        )
    ic = run_off[child]
    c_hi = run_off[child + 1]
    ia = run_off[anchor]
    a_hi = run_off[anchor + 1]
    cap = (c_hi - ic) + (a_hi - ia)
    if cap > b:
        cap = b
    if cap < 0:
        cap = 0
    ca_s = np.empty(cap, np.int32)
    ca_e = np.empty(cap, np.int32)
    ca_comp = np.empty(cap, np.int32)
    ca_need1 = np.empty(cap, np.int16)
    ca_need2 = np.empty(cap, np.int16)
    seg_s = 0
    n_ca = 0
    while ic < c_hi and ia < a_hi:
        ec = r_end[ic]
        ea = r_end[ia]
        seg_e = ec if ec < ea else ea
        x = r_a[ic]
        aa = r_a[ia]
        if x >= 0 and aa >= 0:
            y = r_b[ic]
            ab = r_b[ia]
            left = x == aa or x == ab
            right = y == aa or y == ab
            if left or right:
                ca_s[n_ca] = seg_s
                ca_e[n_ca] = seg_e
                ca_comp[n_ca] = r_comp[ic]
                if left and right:
                    ca_need1[n_ca] = x
                    ca_need2[n_ca] = y
                elif left:
                    ca_need1[n_ca] = y
                    ca_need2[n_ca] = -1
                else:
                    ca_need1[n_ca] = x
                    ca_need2[n_ca] = -1
                n_ca += 1
        seg_s = seg_e
        if ec == seg_e:
            ic += 1
        if ea == seg_e:
            ia += 1
    return ca_s, ca_e, ca_comp, ca_need1, ca_need2, n_ca


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _score_donor_rle(ca_s, ca_e, ca_comp, ca_need1, ca_need2, n_ca, r_end, r_a, r_b, j_lo, j_hi):
    """Merge-walk pre-merged (child, anchor) segments against one candidate donor's RLE stream."""
    cov_j = 0
    conf_j = 0
    worst_j = 0
    wcov_j = 0
    cur_comp = -1
    comp_cov = 0
    count = 0
    ij = j_lo
    for k in range(n_ca):
        ks = ca_s[k]
        ke = ca_e[k]
        cid = ca_comp[k]
        if cid != cur_comp:
            if cur_comp >= 0:
                cov_j += comp_cov
                conf_j += count
                if count > worst_j or (count == worst_j and count > 0 and comp_cov > wcov_j):
                    worst_j = count
                    wcov_j = comp_cov
            cur_comp = cid
            comp_cov = 0
            count = 0
        n1 = ca_need1[k]
        n2 = ca_need2[k]
        while ij < j_hi and r_end[ij] <= ks:
            ij += 1
        pos = ks
        while ij < j_hi and pos < ke:
            je = r_end[ij]
            ov_e = ke if ke < je else je
            u = r_a[ij]
            if u >= 0:
                v = r_b[ij]
                seg_len = ov_e - pos
                comp_cov += seg_len
                ok = (n1 == u or n1 == v) or (n2 >= 0 and (n2 == u or n2 == v))
                if not ok:
                    count += seg_len
            pos = ov_e
            if je == ov_e:
                ij += 1
    if cur_comp >= 0:
        cov_j += comp_cov
        conf_j += count
        if count > worst_j or (count == worst_j and count > 0 and comp_cov > wcov_j):
            worst_j = count
            wcov_j = comp_cov
    return cov_j, conf_j, worst_j, wcov_j


@kernel(overloads=OVERLOADS["second_set.profile"], cache=True, nogil=True)
def profile(raw, ends, child, anchor):
    """Residual raw-copy mismatches given a compatible anchor, per donor."""
    n, b, _ = raw.shape
    coverage = np.zeros(n, np.int64)
    conflicts = np.zeros(n, np.int64)
    worst = np.zeros(n, np.int64)
    worst_cov = np.zeros(n, np.int64)
    if n == 0 or b == 0:
        return coverage, conflicts, worst, worst_cov
    run_off, r_end, r_comp, r_a, r_b = _build_raw_rle(raw, ends)
    ca_s, ca_e, ca_comp, ca_need1, ca_need2, n_ca = _merge_child_anchor(
        run_off, r_end, r_comp, r_a, r_b, child, anchor, b
    )
    for j in range(n):
        if j == child or j == anchor:
            continue
        cov_j, conf_j, worst_j, wcov_j = _score_donor_rle(
            ca_s, ca_e, ca_comp, ca_need1, ca_need2, n_ca, r_end, r_a, r_b, run_off[j], run_off[j + 1]
        )
        coverage[j] = cov_j
        conflicts[j] = conf_j
        worst[j] = worst_j
        worst_cov[j] = wcov_j
    return coverage, conflicts, worst, worst_cov


@kernel(overloads=OVERLOADS["second_set._profile_par"], cache=True, nogil=True, parallel=True)
def _profile_par(raw, ends, child, anchor):
    """Parallel per-donor variant of profile() for small kind==3 target counts."""
    n, b, _ = raw.shape
    coverage = np.zeros(n, np.int64)
    conflicts = np.zeros(n, np.int64)
    worst = np.zeros(n, np.int64)
    worst_cov = np.zeros(n, np.int64)
    if n == 0 or b == 0:
        return coverage, conflicts, worst, worst_cov
    run_off, r_end, r_comp, r_a, r_b = _build_raw_rle(raw, ends)
    ca_s, ca_e, ca_comp, ca_need1, ca_need2, n_ca = _merge_child_anchor(
        run_off, r_end, r_comp, r_a, r_b, child, anchor, b
    )
    for j in prange(n):
        if j == child or j == anchor:
            continue
        cov_j, conf_j, worst_j, wcov_j = _score_donor_rle(
            ca_s, ca_e, ca_comp, ca_need1, ca_need2, n_ca, r_end, r_a, r_b, run_off[j], run_off[j + 1]
        )
        coverage[j] = cov_j
        conflicts[j] = conf_j
        worst[j] = worst_j
        worst_cov[j] = wcov_j
    return coverage, conflicts, worst, worst_cov


@kernel(overloads=OVERLOADS["second_set._score_target"], cache=True, nogil=True)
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
    if width >= eligible:
        members[c, :] = False
        return
    # Single joint rank. A missing parent, wrong anchor and a true
    # complement outside the proposed set are all failures in the fit.
    mass = -math.expm1(-((pairs / 0.2) ** 2))
    evidence_v = -math.expm1(-count / 160.0)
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
    rank0 = mass * evidence_v * strength * comparison * context / (1.0 + (singles / 0.07) ** 2)
    scale[c] = rank0 * math.exp(-burden)


@kernel(overloads=OVERLOADS["second_set._propose_batch_par"], cache=True, nogil=True, parallel=True)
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
    n = len(raw)
    n_comp = len(ends)
    run_off, r_end, r_comp, r_a, r_b = _build_raw_rle(raw, ends)
    for idx in prange(len(targets)):
        c = targets[idx]
        a = edges[c, 0]
        cov = np.zeros(n, np.int64)
        miss = np.zeros(n, np.int64)
        off = np.zeros(n, np.int64)
        worst_cov = np.zeros(n, np.int64)
        ca_s, ca_e, ca_comp, ca_need1, ca_need2, n_ca = _merge_child_anchor(
            run_off, r_end, r_comp, r_a, r_b, c, a, b
        )
        for j in range(n):
            if j == c or j == a:
                continue
            cov_j, conf_j, worst_j, wcov_j = _score_donor_rle(
                ca_s, ca_e, ca_comp, ca_need1, ca_need2, n_ca, r_end, r_a, r_b, run_off[j], run_off[j + 1]
            )
            cov[j] = cov_j
            miss[j] = conf_j
            off[j] = worst_j
            worst_cov[j] = wcov_j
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


@kernel(overloads=OVERLOADS["second_set._propose_core"], cache=True, nogil=True)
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
    for i in range(n):
        p0 = edges[i, 0]
        p1 = edges[i, 1]
        if p0 >= 0:
            children[p0] += 1
        if p1 >= 0:
            children[p1] += 1
    child_off = np.zeros(n + 1, np.int32)
    for i in range(n):
        child_off[i + 1] = child_off[i] + np.int32(children[i])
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


@kernel(overloads=OVERLOADS["second_set.propose"], cache=True, nogil=True)
def propose(x, p, d, b, raw, ends, kind, edges, exposures=None):
    n = len(kind)
    if n < 5 or not np.any(kind == 3):
        return np.zeros((n, n), np.bool_), np.zeros(n)
    if exposures is None:
        lp = paths(x, p)
        er = error_rates(raw, ends)
        sig = signatures(raw)
        exp = exposure_from_tables(x, p, d, b, lp, er, sig)
    else:
        exp = exposures
    return _propose_core(d, b, raw, ends, kind, edges, exp)


@kernel(overloads=OVERLOADS["second_set.release"], cache=True, nogil=True)
def release(x, p, d, b, raw, ends, kind, edges, curve, exposures=None):
    members, score = propose(x, p, d, b, raw, ends, kind, edges, exposures)
    risk = estimate(score, curve)
    for i in range(len(kind)):
        if risk[i] > RELEASE_ERROR:
            members[i, :] = False
    return members, risk
