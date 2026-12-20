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
    run_off = np.zeros(n + 1, np.int64)
    for i in range(n):
        cnt = np.int64(0)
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


def _make_profile(name: str, *, parallel: bool, doc: str):
    """Build the serial and parallel donor-profile kernels from one body (prange lowers to range when serial)."""

    def _impl(raw, ends, child, anchor, runs=None):
        n, b, _ = raw.shape
        coverage = np.zeros(n, np.int64)
        conflicts = np.zeros(n, np.int64)
        worst = np.zeros(n, np.int64)
        worst_cov = np.zeros(n, np.int64)
        if n == 0 or b == 0:
            return coverage, conflicts, worst, worst_cov
        run_off, r_end, r_comp, r_a, r_b = _build_raw_rle(raw, ends) if runs is None else runs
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

    _impl.__name__ = name
    _impl.__qualname__ = name
    _impl.__doc__ = doc
    _impl.__code__ = _impl.__code__.replace(co_name=name, co_qualname=name)
    return kernel(overloads=OVERLOADS[f"second_set.{name}"], cache=True, nogil=True, parallel=parallel)(_impl)


profile = _make_profile(
    "profile", parallel=False, doc="Residual raw-copy mismatches given a compatible anchor, per donor."
)
_profile_par = _make_profile(
    "_profile_par", parallel=True, doc="Parallel per-donor variant of profile() for small kind==3 target counts."
)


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
    child_w,
):
    n = len(scale)
    use_soft = len(child_w) > 0
    desc_prob = np.zeros(n, np.float64)
    desc_prob[c] = 1.0
    if use_soft:
        # Exact max-product descendant propagation (D09-03) via sparse-CSR indexed binary
        # max-heap Dijkstra on w in (0, 1]: O((N + M) log N) per target instead of dense O(N^3).
        heap_v = np.empty(n, np.int32)
        heap_pos = np.full(n, -1, np.int32)
        heap_v[0] = np.int32(c)
        heap_pos[c] = 0
        h_sz = 1
        while h_sz > 0:
            u = heap_v[0]
            heap_pos[u] = -1
            h_sz -= 1
            if h_sz > 0:
                last_v = heap_v[h_sz]
                last_p = desc_prob[last_v]
                pos_h = 0
                while True:
                    left = (pos_h << 1) + 1
                    if left >= h_sz:
                        break
                    right = left + 1
                    best_c = left
                    if right < h_sz and desc_prob[heap_v[right]] > desc_prob[heap_v[left]]:
                        best_c = right
                    cv = heap_v[best_c]
                    if desc_prob[cv] > last_p:
                        heap_v[pos_h] = cv
                        heap_pos[cv] = pos_h
                        pos_h = best_c
                    else:
                        break
                heap_v[pos_h] = last_v
                heap_pos[last_v] = pos_h
            du = desc_prob[u]
            for epos in range(child_off[u], child_off[u + 1]):
                ch = child_idx[epos]
                cand_d = du * child_w[epos]
                if cand_d > desc_prob[ch]:
                    desc_prob[ch] = cand_d
                    idx = heap_pos[ch]
                    if idx < 0:
                        idx = h_sz
                        h_sz += 1
                    while idx > 0:
                        par = (idx - 1) >> 1
                        pv = heap_v[par]
                        if cand_d > desc_prob[pv]:
                            heap_v[idx] = pv
                            heap_pos[pv] = idx
                            idx = par
                        else:
                            break
                    heap_v[idx] = ch
                    heap_pos[ch] = idx
    else:
        queue = np.empty(n, np.int32)
        queue[0] = c
        qstart = 0
        qstop = 1
        while qstart < qstop:
            u = queue[qstart]
            qstart += 1
            for pos in range(child_off[u], child_off[u + 1]):
                ch = child_idx[pos]
                if desc_prob[ch] < 1.0:
                    desc_prob[ch] = 1.0
                    queue[qstop] = ch
                    qstop += 1
    rank = np.full(n, 2.0)
    min_cov_gate = 1.0
    eligible = 0
    eligible_mass = 0.0
    denom_b = max(1, b)
    for j in range(n):
        if j == c or j == a or desc_prob[j] >= 1.0 - 1.0e-12:
            continue
        dp = desc_prob[j]
        g_j = -math.expm1(-50.0 * (cov[j] / denom_b))
        eff_g = (1.0 - dp) * g_j + dp * 1.0
        if eff_g < min_cov_gate:
            min_cov_gate = eff_g
        raw_r = (miss[j] + 0.5) / (cov[j] + 1.0)
        rank[j] = (1.0 - dp) * raw_r + dp * 2.0
        eligible += 1
        eligible_mass += 1.0 - dp
    if min_cov_gate <= 0.0 or eligible < 3:
        return
    # A disjunction contains at least two alternatives, including every
    # tie at the boundary. Preserve competitors just as compatible as
    # the leader after one component's discordance is discounted.
    first = np.inf
    second = np.inf
    third = np.inf
    for j in range(n):
        rv = rank[j]
        if rv < first:
            third = second
            second = first
            first = rv
        elif rv < second:
            third = second
            second = rv
        elif rv < third:
            third = rv
    width = 0
    eff_width = 0.0
    # Smooth Boltzmann/Laplace-weighted top-candidate summaries & continuous corroboration (D09-16)
    # plus C1 coverage-ratio localized-error rescue & soft subset concentration (D09-17).
    w1_sum = 0.0
    count_num = 0.0
    conflict_num = 0.0
    local_num = 0.0
    gap_num = 0.0
    ws_sum = 0.0
    disp_num = 0.0
    corrob_w = 1.0
    for j in range(n):
        if j == c or j == a or desc_prob[j] >= 1.0 - 1.0e-12:
            continue
        rem_cov = cov[j] - worst_cov[j]
        can_drop = n_comp > 1 and rem_cov > 0
        dp = desc_prob[j]
        available = 1.0 - dp
        loco = available * ((miss[j] - off[j] + 0.5) / (rem_cov + 1.0)) + 2.0 * dp if can_drop else rank[j]
        # C1-smooth coverage-matched localized-error rescue (D09-17):
        # full loco_matched credit for rem_cov / cov >= 0.5, smoothly interpolating back to rank[j] below 0.5.
        # Dropping a discordant component cannot restore an excluded descendant.
        loco_matched = available * ((miss[j] - off[j] + 0.5) / (cov[j] + 1.0)) + 2.0 * dp
        if can_drop:
            rem_ratio = rem_cov / max(1, cov[j])
            deficit = max(0.0, 0.5 - rem_ratio) * 2.0
            eff_loco = loco_matched + (rank[j] - loco_matched) * (deficit * deficit)
        else:
            eff_loco = rank[j]
        in_set = rank[j] <= second or (can_drop and eff_loco <= first)
        if in_set:
            members[c, j] = True
            width += 1
            eff_width += available
        else:
            m_gap = rank[j] - second
            if can_drop:
                l_gap = eff_loco - first
                if l_gap < m_gap:
                    m_gap = l_gap
            if m_gap < 0.1:
                eff_width += available * math.exp(-200.0 * max(0.0, m_gap))
        # Continuous corroboration weight over leading candidates (D09-16).
        c_j = -math.expm1(-2.0 * max(0.0, children[j]))
        d2_j = max(0.0, rank[j] - second)
        if d2_j < 0.1:
            w2_j = math.exp(-500.0 * d2_j)
            cand_corrob = 1.0 - w2_j * (1.0 - c_j)
            if cand_corrob < corrob_w:
                corrob_w = cand_corrob
        # Boltzmann-weighted summaries around rank == first (D09-16).
        d1_j = rank[j] - first
        if d1_j < 0.1:
            w1_j = math.exp(-500.0 * max(0.0, d1_j))
            w1_sum += w1_j
            count_num += w1_j * cov[j]
            conflict_num += w1_j * (miss[j] / (1.0 + cov[j]))
            loc_j = d[c, j, D_INCOMPATIBLE] / d[c, j, D_KNOWN] if d[c, j, D_KNOWN] > 0 else 1.0
            local_num += w1_j * loc_j
            gap_num += w1_j * abs(depth[a] - depth[j])
        # Laplace-weighted dispersed error around rank == second (D09-16).
        ds_j = abs(rank[j] - second)
        if ds_j < 0.1:
            ws_j = math.exp(-500.0 * ds_j)
            ws_sum += ws_j
            disp_num += ws_j * loco
    if width >= eligible:
        members[c, :] = False
        return
    excl_frac = max(0.0, (eligible_mass - eff_width) / max(1.0, eligible_mass - 2.0))
    conc_factor = -math.expm1(-6.0 * excl_frac)
    count = count_num / w1_sum if w1_sum > 0.0 else float(b)
    conflict = conflict_num / w1_sum if w1_sum > 0.0 else 0.0
    local = local_num / w1_sum if w1_sum > 0.0 else 0.0
    gap = gap_num / w1_sum if w1_sum > 0.0 else 0.0
    dispersed = disp_num / ws_sum if ws_sum > 0.0 else 0.0
    # Single joint rank. A missing parent, wrong anchor and a true
    # complement outside the proposed set are all failures in the fit.
    mass = -math.expm1(-((pairs / 0.2) ** 2))
    evidence_v = -math.expm1(-count / 160.0)
    strength = math.exp(-165.0 * conflict - 65.0 * local - SET_UNEXPLAINED_WEIGHT * unexplained)
    comparison = math.sqrt((-math.expm1(-10.0 * third)) * math.exp(-6.0 * second))
    # One missing parent and two related substitutes can fit almost
    # perfectly when the rest of the panel supplies little confirmation.
    p4 = pairs * pairs
    p4 = p4 * p4
    p0_4 = 0.16 * 0.16
    p0_4 = p0_4 * p0_4
    context = math.exp(-6.0 * dispersed) * (p4 / (p4 + p0_4))
    # Relatives may jointly stand in for a missing parent. Discount
    # mismatched generations most where identical genotypes recur.
    # If all leading candidates already have named offspring elsewhere
    # and the runner's conflict is localized, that is evidence of a
    # genuine ambiguity. It can soften but never reverse the penalty.
    burden = (gap / 0.5) ** 4 * related / (1.0 + related) + (singles / 0.02) ** 2 + background
    contrast = max(0.0, second - dispersed) / (dispersed + 0.001)
    burden /= 1.0 + corrob_w * (contrast * math.exp(-120.0 * dispersed)) ** 2
    rank0 = mass * evidence_v * strength * comparison * context / (1.0 + (singles / 0.07) ** 2)
    scale[c] = rank0 * math.exp(-burden) * min_cov_gate * conc_factor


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
    child_w,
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
            child_w,
        )


@kernel(overloads=OVERLOADS["second_set._propose_core"], cache=True, nogil=True)
def _propose_core(d, b, raw, ends, kind, edges, exposures, soft=None):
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
    if soft is not None:
        p_mat, pair_probs = soft
        pairs = np.sum(pair_probs) / n
    else:
        p_mat = np.empty((0, 0), np.float64)
        pairs = np.sum(kind == 0) / n
    singles = np.sum(kind == 2) / n
    if pairs <= 0.0:
        return members, scale
    children = np.zeros(n, np.float64)
    child_off = np.zeros(n + 1, np.int32)
    if p_mat.shape[0] > 0:
        deg = np.zeros(n, np.int32)
        for ch in range(n):
            for u in range(n):
                if ch == u:
                    continue
                pe = p_mat[ch, u]
                if pe > 0.0:
                    children[u] += pe
                    deg[u] += 1
        for u in range(n):
            child_off[u + 1] = child_off[u] + deg[u]
        m_edges = child_off[n]
        child_idx = np.empty(m_edges, np.int32)
        child_w = np.empty(m_edges, np.float64)
        cursor = child_off[:-1].copy()
        for ch in range(n):
            for u in range(n):
                if ch == u:
                    continue
                pe = p_mat[ch, u]
                if pe > 0.0:
                    pos_e = cursor[u]
                    child_idx[pos_e] = np.int32(ch)
                    child_w[pos_e] = 1.0 if pe > 1.0 else pe
                    cursor[u] = pos_e + 1
    else:
        children_i = np.zeros(n, np.int64)
        for i in range(n):
            p0 = edges[i, 0]
            p1 = edges[i, 1]
            if p0 >= 0:
                children_i[p0] += 1
            if p1 >= 0:
                children_i[p1] += 1
        for i in range(n):
            children[i] = float(children_i[i])
            child_off[i + 1] = child_off[i] + np.int32(children_i[i])
        child_idx = np.empty(child_off[n], np.int32)
        child_w = np.empty(0, np.float64)
        cursor = child_off[:-1].copy()
        for i in range(n):
            p0 = edges[i, 0]
            p1 = edges[i, 1]
            if p0 >= 0:
                child_idx[cursor[p0]] = np.int32(i)
                cursor[p0] += 1
            if p1 >= 0:
                child_idx[cursor[p1]] = np.int32(i)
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
            child_w,
        )
    else:
        # Same raw panel for each anchor. Keep donor parallelism and share its read-only runs.
        runs = _build_raw_rle(raw, ends)
        for idx in range(m_targets):
            c = targets[idx]
            a = edges[c, 0]
            cov, miss, off, worst_cov = _profile_par(raw, ends, c, a, runs)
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
                child_w,
            )
    return members, scale


@kernel(overloads=OVERLOADS["second_set.propose"], cache=True, nogil=True)
def propose(x, p, d, b, raw, ends, kind, edges, exposures=None, soft=None):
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
    if soft is None:
        return _propose_core(d, b, raw, ends, kind, edges, exp)
    return _propose_core(d, b, raw, ends, kind, edges, exp, soft)


@kernel(overloads=OVERLOADS["second_set.release"], cache=True, nogil=True)
def release(x, p, d, b, raw, ends, kind, edges, curve, exposures=None, soft=None):
    if soft is None:
        members, score = propose(x, p, d, b, raw, ends, kind, edges, exposures)
    else:
        members, score = propose(x, p, d, b, raw, ends, kind, edges, exposures, soft)
    risk = estimate(score, curve)
    for i in range(len(kind)):
        if risk[i] > RELEASE_ERROR:
            members[i, :] = False
    return members, risk
