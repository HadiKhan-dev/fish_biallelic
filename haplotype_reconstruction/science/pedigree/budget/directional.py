"""Each potential dyad scored in the direction child i -> candidate parent j."""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    B_SCALE,
    D_DONOR_HOMO,
    D_INCOMPATIBLE,
    D_KNOWN,
    ER_ABA,
    ER_CHANGES,
    ER_COVERAGE,
    ER_PRIVATE,
    ER_VOLATILITY,
    H_SCALE,
    VOLATILITY_RUN_SCALE,
)

NAMES = (
    "obs local raw raw_dispersed components long local_het raw_het same exposure exposure_reverse "
    "donor_switch offspring_switch shared loss donor_forced recipient_forced overlap outside rare "
    "rare_excess switch_per_component share_fraction unexplained noncoin rare_homo "
).split()
NAMES += (
    "ABA unique changes volatility strength global_ABA global_unique global_changes global_volatility "
    "global_strength other_ABA other_unique other_changes other_volatility other_strength "
).split()
NAMES += "median_conf median_opposite min_candidate min_other ncomp bins".split()
assert len(NAMES) == 47


@kernel(overloads=OVERLOADS["directional.error_rates"], cache=True, nogil=True)
def error_rates(r, ends):
    n, b, _ = r.shape
    stats = np.zeros((n, 5))
    if b == 0 or n == 0:
        return stats
    K = max(1, int(r.max()) + 1)
    count = np.zeros((b, K), np.int32)
    for i in range(n):
        for j in range(b):
            for k in range(2):
                a = r[i, j, k]
                if a >= 0:
                    count[j, a] += 1
    for i in range(n):
        lo = 0
        for hi in ends:
            x = y = v = w = -1
            run = 0
            n_trans = 0
            for j in range(lo, hi):
                a, c = r[i, j]
                if min(a, c) < 0:
                    continue
                a, c = min(a, c), max(a, c)
                stats[i, ER_COVERAGE] += 1.0
                own = 1 + int(a == c)
                stats[i, ER_PRIVATE] += int(count[j, a] <= own) + int(count[j, c] <= own)
                if x == a and y == c:
                    run += 1
                else:
                    if x >= 0:
                        stats[i, ER_CHANGES] += 1.0
                        wt = 0.5 if n_trans == 0 else 1.0
                        stats[i, ER_VOLATILITY] += wt * math.exp(-run / VOLATILITY_RUN_SCALE)
                        n_trans += 1
                        if v == a and w == c:
                            stats[i, ER_ABA] += 1.0
                    v, w = x, y
                    x, y = a, c
                    run = 1
            if n_trans > 0:
                stats[i, ER_VOLATILITY] += 0.5 * math.exp(-run / VOLATILITY_RUN_SCALE)
            lo = hi
        stats[i, :] /= b
    return stats


@kernel(overloads=OVERLOADS["directional.observations"], cache=True, nogil=True)
def observations(r):
    n, b, _ = r.shape
    if b == 0 or n == 0:
        return np.zeros((b, 1), np.int32)
    counts = np.zeros((b, max(1, 1 + int(r.max()))), np.int32)
    for i in range(n):
        for j in range(b):
            for k in range(2):
                v = r[i, j, k]
                if v >= 0:
                    counts[j, v] += 1
    return counts


@kernel(overloads=OVERLOADS["directional._observe_into"], cache=True, nogil=True)
def _observe_into(dyads, r, ends, s, counts, stats, c, j, out):
    n, b, _ = r.shape
    local = dyads[c, j, D_INCOMPATIBLE]
    obs = dyads[c, j, D_KNOWN]
    raw = worst = longest = components = 0
    donor = child = inherit = other = donated = loss = hand = rare = rare_excess = homo = het = exposure = outside = 0
    sym = hetero = reverse = 0
    het = obs - dyads[c, j, D_DONOR_HOMO]
    lo = 0
    for hi in ends:
        x = y = u = v = trans = yres = -1
        run = conf = 0
        for k in range(lo, hi):
            a, d = r[c, k]
            m, n0 = r[j, k]
            if min(a, d, m, n0) < 0:
                continue
            a, d = np.int64(min(a, d)), np.int64(max(a, d))
            m, n0 = np.int64(min(m, n0)), np.int64(max(m, n0))
            if x >= 0:
                cchange = a != x or d != y
                dchange = m != u or n0 != v
                donor += int(dchange)
                child += int(cchange)
                if cchange and dchange:
                    good = True
                    for label in (x, y, u, v, a, d, m, n0):
                        if int(a == label) + int(d == label) - int(x == label) - int(y == label) != int(
                            m == label
                        ) + int(n0 == label) - int(u == label) - int(v == label):
                            good = False
                            break
                    inherit += int(good)
            x, y, u, v = a, d, m, n0
            l0 = a == m or a == n0
            l1 = d == m or d == n0
            m0 = m == a or m == d
            m1 = n0 == a or n0 == d
            sym += int(a == m and d == n0)
            hetero += int(m != n0)
            if not (l0 or l1):
                raw += 1
                conf += 1
                run += 1
                longest = max(longest, run)
                outside += int(m != n0)
                rmin = min(
                    counts[k, a] - int(a == d),
                    counts[k, d] - int(a == d),
                    counts[k, m] - int(m == n0),
                    counts[k, n0] - int(m == n0),
                )
                rare += int(rmin <= 1)
                rare_excess += int(rmin < 3)
                homo += int(a == d or m == n0)
            else:
                run = 0
                exposure += int(l0 != l1)
                reverse += int(m0 != m1)
                if l0 != l1 or a == d:
                    given = a if l0 else d
                    remainder = d if l0 else a
                    if trans >= 0:
                        s1 = given != trans
                        s2 = remainder != yres
                        if s1 and s2:
                            loss += 1
                            hand += int(given == yres or trans == remainder)
                        elif s1:
                            donated += 1
                        elif s2:
                            other += 1
                    trans = given
                    yres = remainder
        worst = max(worst, conf)
        components += int(conf > 0)
        lo = hi
    w = max(1, obs)
    b_safe = max(1, b)
    n_comp = len(ends)
    out[0] = obs / b_safe
    out[1] = local / b_safe
    out[2] = raw / b_safe
    out[3] = (raw - worst) / b_safe
    out[4] = components / max(1, n_comp)
    out[5] = longest / b_safe
    out[6] = het / w
    out[7] = hetero / w
    out[8] = sym / w
    out[9] = exposure / w
    out[10] = reverse / w
    out[11] = donor / w
    out[12] = child / w
    out[13] = inherit / w
    out[14] = loss / w
    out[15] = donated / w
    out[16] = other / w
    out[17] = hand / w
    out[18] = outside / b_safe
    out[19] = rare / b_safe
    out[20] = (raw - rare_excess) / b_safe
    out[21] = donor / max(1, n_comp)
    out[22] = inherit / (1.0 + donor)
    out[23] = (donor + 1.0) / (child + 1.0)
    out[24] = (raw - longest) / b_safe
    out[25] = homo / b_safe
    for l in range(5):
        out[26 + l] = s[c, l]
        out[31 + l] = stats[l]
        out[36 + l] = s[j, l]
    out[41] = 0.0
    out[42] = 0.0
    out[43] = 0.0
    out[44] = 0.0
    out[45] = n_comp / (n_comp + H_SCALE)
    out[46] = b / (b + B_SCALE)


@kernel(overloads=OVERLOADS["directional.observe"], cache=True, nogil=True)
def observe(dyads, r, ends, s, counts, stats, c, j):
    out = np.zeros(47)
    _observe_into(dyads, r, ends, s, counts, stats, c, j, out)
    return out


@kernel(overloads=OVERLOADS["directional.predict_one"], cache=True, nogil=True)
def predict_one(a, base, trees):
    v = base
    for tree in trees:
        j = 0
        while tree[j, 0] >= 0:
            if np.float32(a[int(tree[j, 0])]) <= tree[j, 1]:
                j = int(tree[j, 2])
            else:
                j = int(tree[j, 3])
        v += tree[j, 1]
    return v


@kernel(overloads=OVERLOADS["directional._absence_core"], cache=True, nogil=True, parallel=True)
def _absence_core(d, r, ends, edges, base, trees, s):
    n, b, _ = r.shape
    scores = np.full(n, -100.0)
    if b == 0 or n < 4:
        return scores
    stats = s.sum(axis=0) / n
    counts = observations(r)
    med = np.empty(n)
    best = np.full(n, 2.0)
    second = np.full(n, 2.0)
    for i in prange(n):
        b_val = 2.0
        s_val = 2.0
        if n <= 1:
            med[i] = 2.0
        else:
            row = np.empty(n - 1)
            pos = 0
            for j in range(n):
                if i == j:
                    continue
                rate = (d[i, j, D_INCOMPATIBLE] / b + 1.0 / b) / (d[i, j, D_KNOWN] / b + 1.0 / b)
                row[pos] = rate
                pos += 1
                if rate < b_val:
                    s_val = b_val
                    b_val = rate
                elif rate < s_val:
                    s_val = rate
            med[i] = np.median(row)
        best[i] = b_val
        second[i] = s_val
    # Sample-mean raw unordered trajectory changes in the reduced panel.
    # A nearly static panel provides little evidence to distinguish a
    # corrupted direct transmission from a genuinely unsampled donor.
    uncertainty = (
        100.0 * stats[ER_PRIVATE]
        + 40.0 * stats[ER_VOLATILITY]
        + 3.0 * math.exp(-stats[ER_CHANGES] * b / 8.0)
    )
    # Pre-filter active targets so static prange(n_active) load-balances evenly even when
    # parentless/orphan samples are clustered in contiguous sample-index blocks.
    cred = np.zeros(n)
    for c in prange(n):
        ci = np.int64(c)
        if edges[ci, 0] >= 0:
            continue
        visible = 1.0
        conflict = 1.0
        options = 0
        for j in range(n):
            if j == ci or edges[j, 0] == ci or edges[j, 1] == ci:
                continue
            options += 1
            visible = min(visible, d[ci, j, D_KNOWN] / b)
            conflict = min(conflict, d[ci, j, D_INCOMPATIBLE] / b)
        if not options or min(visible, conflict) <= 0.0:
            continue
        val = -math.expm1(-conflict / 0.035) * s[ci, ER_COVERAGE] * visible
        if val > 0.0:
            cred[ci] = val
    active = np.empty(n, np.int64)
    n_active = 0
    for c in range(n):
        if cred[c] > 0.0:
            active[n_active] = c
            n_active += 1
    for idx in prange(n_active):
        ci = active[idx]
        credibility = cred[ci]
        # Negative fitted directed log odds. Retain the most plausible rival.
        worst = -100.0
        features = np.empty(47)
        for j in range(n):
            if j == ci or edges[j, 0] == ci or edges[j, 1] == ci:
                continue
            _observe_into(d, r, ends, s, counts, stats, ci, j, features)
            rate_cj = (d[ci, j, D_INCOMPATIBLE] / b + 1.0 / b) / (d[ci, j, D_KNOWN] / b + 1.0 / b)
            rate_jc = (d[j, ci, D_INCOMPATIBLE] / b + 1.0 / b) / (d[j, ci, D_KNOWN] / b + 1.0 / b)
            features[41] = med[ci]
            features[42] = med[j]
            features[43] = second[ci] if best[ci] == rate_cj else best[ci]
            features[44] = second[j] if best[j] == rate_jc else best[j]
            worst = max(worst, predict_one(features, base, trees))
        scores[ci] = max(-100.0, -worst - uncertainty + math.log(credibility))
    return scores


@kernel(overloads=OVERLOADS["directional.absence"], cache=True, nogil=True)
def absence(d, r, ends, edges, base, trees, rates=None):
    """Observable exclusion score for every parentless target, positive log-scale support.

    A supplied edge (child, either parent) is a final irreversible direction.  Only
    such directions can remove a candidate from the reverse search. Inputs are
    adjacent-column reduced with matching raw/local missingness. Missing evidence
    returns -100 before risk interpolation.
    """
    n, b, _ = r.shape
    if b == 0 or n < 4:
        return np.full(n, -100.0)
    if rates is None:
        s = error_rates(r, ends)
    else:
        s = rates
    return _absence_core(d, r, ends, edges, base, trees, s)
