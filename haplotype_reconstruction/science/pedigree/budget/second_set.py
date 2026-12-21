"""Joint coverage of a supported parent and a disjunction of complements.

No candidate is itself an edge. The set is unordered. A unique leading
score cannot give a member a stronger assertion than the primary model.
"""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from . import parameters as param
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
from .preprocessing import _gbdt_eval
from .similarity import complement_table


@kernel(overloads="i16[3], i64[1], f64[3], i64", cache=True, nogil=True)
def _donor_profile(raw, ends, costs, j):
    """Integrate each assignment at the same threshold before dropping any component."""
    total = miss = worst = worst_cov = 0.0
    lo = 0
    for hi in ends:
        count = cov = 0.0
        for k in range(lo, hi):
            u, v = raw[j, k, 0], raw[j, k, 1]
            if min(u, v) < 0:
                continue
            failed = min(costs[k, u, 1], costs[k, v, 1])
            cov += max(costs[k, u, 0], costs[k, v, 0]) + failed
            count += failed
        total += cov
        miss += count
        if count > worst or (count == worst and count > 0.0 and cov > worst_cov):
            worst = count
            worst_cov = cov
        lo = hi
    return total, miss, worst, worst_cov


def _make_profile(name: str, *, parallel: bool, doc: str):
    """Build the serial and parallel kernels from one donor loop."""

    def _impl(raw, ends, evidence, child, anchor):
        n = len(raw)
        coverage = np.zeros(n)
        conflicts = np.zeros(n)
        worst = np.zeros(n)
        worst_cov = np.zeros(n)
        if child < 0 or anchor < 0 or child >= n or anchor >= n:
            return coverage, conflicts, worst, worst_cov
        costs = complement_table(raw, evidence, child, anchor)
        for j in prange(n):
            if j != child and j != anchor:
                coverage[j], conflicts[j], worst[j], worst_cov[j] = _donor_profile(
                    raw, ends, costs, np.int64(j)
                )
        return coverage, conflicts, worst, worst_cov

    _impl.__name__ = name
    _impl.__qualname__ = name
    _impl.__doc__ = doc
    _impl.__code__ = _impl.__code__.replace(co_name=name, co_qualname=name)
    return kernel(overloads=OVERLOADS[f"second_set.{name}"], cache=True, nogil=True, parallel=parallel)(_impl)


profile = _make_profile(
    "profile", parallel=False, doc="Residual transmission conflicts given a compatible anchor, per donor."
)
_profile_par = _make_profile(
    "_profile_par", parallel=True, doc="Parallel per-donor variant of profile() for small kind==3 target counts."
)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _bucket(key):
    """Bit length of a nonnegative 64-bit integer, 0 for an exact key match."""
    result = 0
    for shift in (32, 16, 8, 4, 2, 1):
        above = key >> np.uint64(shift)
        if above:
            result += shift
            key = above
    return result + int(key > 0)


@kernel(overloads="i64, i32[1]*2, f64[1]", cache=True, nogil=True)
def _descendants(c, child_off, child_idx, child_w):
    """Exact max-product Dijkstra on nonnegative binary64 keys in a monotone radix heap.

    Each improving key is <= the last extracted probability (edge weights <= 1).
    Partition pending entries by the highest bit in which they differ from it.
    Bucket 0 holds all equal keys, including confirmed descendants. Rebuilding
    any other bucket moves its members into strictly lower buckets. Improvements
    never increase a bucket index. At most 64 moves per node, O(N + M) overall.
    """
    n = len(child_off) - 1
    desc = np.zeros(n)
    desc[c] = 1.0
    key = desc.view(np.uint64)
    last = key[c]
    head = np.full(65, -1, np.int32)
    head[0] = c
    nxt = np.empty(n, np.int32)
    prev = np.empty(n, np.int32)
    nxt[c] = -1
    while True:
        if head[0] < 0:
            bucket = 1
            while bucket < 65 and head[bucket] < 0:
                bucket += 1
            if bucket == 65:
                break
            i = head[bucket]
            last = key[i]
            while i >= 0:
                last = max(last, key[i])
                i = nxt[i]
            i = head[bucket]
            head[bucket] = -1
            while i >= 0:
                following = nxt[i]
                other = _bucket(last ^ key[i])
                j = head[other]
                nxt[i] = j
                prev[i] = -1
                if j >= 0:
                    prev[j] = i
                head[other] = i
                i = following
        u = head[0]
        head[0] = nxt[u]
        du = desc[u]
        for pos in range(child_off[u], child_off[u + 1]):
            child = child_idx[pos]
            proposal = du * child_w[pos]
            if proposal <= desc[child]:
                continue
            if desc[child] > 0.0:
                prev_key = _bucket(last ^ key[child])
                j, i = prev[child], nxt[child]
                if j >= 0:
                    nxt[j] = i
                else:
                    head[prev_key] = i
                if i >= 0:
                    prev[i] = j
            desc[child] = proposal
            bucket = _bucket(last ^ key[child])
            i = head[bucket]
            nxt[child] = i
            prev[child] = -1
            if i >= 0:
                prev[i] = child
            head[bucket] = child
    return desc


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
    if len(child_w):
        desc_prob = _descendants(c, child_off, child_idx, child_w)
    else:
        desc_prob = np.zeros(n, np.float64)
        desc_prob[c] = 1.0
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
    evidence,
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
    n_comp = len(ends)
    for idx in prange(len(targets)):
        c = targets[idx]
        a = edges[c, 0]
        cov, miss, off, worst_cov = profile(raw, ends, evidence, c, a)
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
def _propose_core(d, b, raw, ends, evidence, kind, edges, exposures, soft=None):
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
            evidence,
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
        for idx in range(m_targets):
            c = targets[idx]
            a = edges[c, 0]
            cov, miss, off, worst_cov = _profile_par(raw, ends, evidence, c, a)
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
def propose(x, p, d, b, raw, ends, evidence, kind, edges, exposures=None, soft=None):
    n = len(kind)
    if n < 5 or not np.any(kind == 3):
        return np.zeros((n, n), np.bool_), np.zeros(n)
    if exposures is None:
        lp = paths(x, p)
        er = error_rates(raw, ends, evidence)
        sig = signatures(raw, evidence)
        exp = exposure_from_tables(x, p, d, b, lp, er, sig)
    else:
        exp = exposures
    if soft is None:
        return _propose_core(d, b, raw, ends, evidence, kind, edges, exp)
    return _propose_core(d, b, raw, ends, evidence, kind, edges, exp, soft)


# The graph has already been solved. These predictors rank the complete
# disjunction, including the possibility that the second parent is absent.
JOINT_NAMES = (
    "log_complement_evidence",
    "child_pair_score",
    "child_single_score",
    "child_partial_score",
    "pair_mass",
    "anchor_depth",
    "child_depth",
    "other_children_of_anchor",
    "panel_sharing",
    "panel_private",
    "unexplained_mass",
    "anchor_opportunity",
    "coparent_conflict",
    "coparent_vote",
    "opportunity",
    "pair_coverage",
    "pair_error",
    "pair_exchange_diff",
    "pair_family_votes",
    "pair_gap",
    "pair_longest_tract",
    "pair_min_novelty",
    "pair_novelty",
    "pair_repeat",
    "pair_reverse",
    "panel_error",
    "panel_het",
    "panel_mass",
    "panel_mean_novelty",
    "panel_unexplained",
    "single_changes",
    "single_change_diff",
    "single_change_ratio",
    "single_coverage",
    "single_error",
    "single_exchanges",
    "single_exchange_diff",
    "single_exposed",
    "single_family_votes",
    "single_identical",
    "single_reverse_score",
    "single_rev_exchanges",
    "single_runner",
    "single_score",
    "single_tract",
)
_JOINT_COLUMNS = (
    param.X_COPARENT_CONFLICT,
    param.X_COPARENT_VOTE,
    param.X_OPPORTUNITY,
    param.X_PAIR_COVERAGE,
    param.X_PAIR_ERROR,
    param.X_PAIR_EXCHANGE_DIFF,
    param.X_PAIR_FAMILY_VOTES,
    param.X_PAIR_GAP,
    param.X_PAIR_LONGEST_TRACT,
    param.X_PAIR_MIN_NOVELTY,
    param.X_PAIR_NOVELTY,
    param.X_PAIR_REPEAT,
    param.X_PAIR_REVERSE,
    param.X_PANEL_ERROR,
    param.X_PANEL_HET,
    param.X_PANEL_MASS,
    param.X_PANEL_MEAN_NOVELTY,
    param.X_PANEL_UNEXPLAINED,
    param.X_SINGLE_CHANGES,
    param.X_SINGLE_CHANGE_DIFF,
    param.X_SINGLE_CHANGE_RATIO,
    param.X_SINGLE_COVERAGE,
    param.X_SINGLE_ERROR,
    param.X_SINGLE_EXCHANGES,
    param.X_SINGLE_EXCHANGE_DIFF,
    param.X_SINGLE_EXPOSED,
    param.X_SINGLE_FAMILY_VOTES,
    param.X_SINGLE_IDENTICAL,
    param.X_SINGLE_REVERSE_SCORE,
    param.X_SINGLE_REV_EXCHANGES,
    param.X_SINGLE_RUNNER,
    param.X_SINGLE_SCORE,
    param.X_SINGLE_TRACT,
)
assert len(JOINT_NAMES) == 12 + len(_JOINT_COLUMNS)


@kernel(overloads=OVERLOADS["second_set.release"], cache=True, nogil=True)
def release(x, p, d, b, raw, ends, evidence, kind, edges, curve, scores, risks, base, trees, exposures, soft):
    """Rank the joint claim after withdrawals. No individual edge is added by this step."""
    members, support = propose(x, p, d, b, raw, ends, evidence, kind, edges, exposures, soft)
    private, unexplained, sharing, depth = exposures
    links, pairs = soft
    n = len(kind)
    if n == 0:
        return members, support
    pair_mass = np.sum(pairs) / n
    features = np.empty(len(JOINT_NAMES))
    tiny = np.finfo(np.float64).tiny
    for c in range(n):
        raw_score = support[c]
        if raw_score <= 0.0:
            continue
        anchor = edges[c, 0]
        features[0] = math.log(max(raw_score, tiny))
        features[1] = scores[c, param.KIND_PAIR]
        features[2] = scores[c, param.KIND_SINGLE]
        features[3] = scores[c, param.KIND_PARTIAL]
        features[4] = pair_mass
        features[5] = depth[anchor]
        features[6] = depth[c]
        # The named edge contributes one unit to the anchor's total.
        features[7] = np.sum(links[:, anchor]) - 1.0
        features[8] = sharing
        features[9] = private
        features[10] = unexplained
        features[11] = x[anchor, param.X_OPPORTUNITY]
        for j, col in enumerate(_JOINT_COLUMNS):
            features[12 + j] = x[c, col]
        # Average fitted probabilities across independently subsampled forests. Compute
        # both tails directly so a near-certain prediction does not lose its complement.
        success = 0.0
        failure = 0.0
        for j in range(trees.shape[0]):
            log_odds = _gbdt_eval(features, base, trees[j])
            tail = math.exp(-abs(log_odds))
            small = tail / (1.0 + tail)
            large = 1.0 / (1.0 + tail)
            if log_odds >= 0.0:
                success += large
                failure += small
            else:
                success += small
                failure += large
        # Odds of 1 / RELEASE_ERROR have unit rank on the empirical table.
        z = RELEASE_ERROR * success / max(failure, tiny)
        if raw_score < tiny:
            # Preserve zero as no support at the lower limit of the log predictor.
            t = raw_score / tiny
            z *= t * t * (3.0 - 2.0 * t)
        support[c] = z
    risk = estimate(support, curve)
    for i in range(n):
        # A joint statement cannot be reported as safer than its named anchor.
        risk[i] = max(risk[i], risks[i, param.KIND_PARTIAL])
        if risk[i] > RELEASE_ERROR:
            members[i, :] = False
    return members, risk
