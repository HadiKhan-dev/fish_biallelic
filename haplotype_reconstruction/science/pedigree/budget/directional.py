"""Each potential dyad scored in the direction child i -> candidate parent j."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS

NAMES = (
    "obs local raw raw_dispersed components long local_het raw_het same exposure exposure_reverse "
    "donor_switch offspring_switch shared loss donor_forced recipient_forced overlap outside rare "
    "rare_excess switch_per_component share_fraction unexplained noncoin rare_homo "
).split()
NAMES += (
    "ABA unique changes volatility strength global_ABA global_unique global_changes global_volatility "
    "global_strength other_ABA other_unique other_changes other_volatility other_strength "
).split()
NAMES += "mean_conf mean_opposite min_candidate min_other ncomp bins".split()
assert len(NAMES) == 47


@kernel(overloads=OVERLOADS["directional.error_rates"], cache=True, nogil=True)
def error_rates(r, ends):
    n, b, _ = r.shape
    K = max(1, r.max() + 1)
    stats = np.zeros((n, 5))
    count = np.zeros((b, K))
    for i in range(n):
        for j in range(b):
            for k in range(2):
                a = r[i, j, k]
                if a >= 0:
                    count[j, a] += 1.0
    for i in range(n):
        lo = 0
        for hi in ends:
            x = y = v = w = -1
            run = 0
            for j in range(lo, hi):
                a, c = r[i, j]
                if min(a, c) < 0:
                    continue
                a, c = min(a, c), max(a, c)
                stats[i, 4] += 1.0
                stats[i, 1] += int(count[j, a] < 1.5) + int(count[j, c] < 1.5)
                if x == a and y == c:
                    run += 1
                else:
                    if x >= 0:
                        stats[i, 2] += 1.0
                        stats[i, 3] += math.exp(-run / 3.0)
                        if v == a and w == c:
                            stats[i, 0] += 1.0
                    v, w = x, y
                    x, y = a, c
                    run = 1
            lo = hi
        stats[i, :] /= b
    return stats


@kernel(overloads=OVERLOADS["directional.observations"], cache=True, nogil=True)
def observations(r):
    n, b, _ = r.shape
    counts = np.zeros((b, max(1, 1 + r.max())), np.int32)
    for i in range(n):
        for j in range(b):
            for k in range(2):
                v = r[i, j, k]
                if v >= 0:
                    counts[j, v] += 1
    return counts


@kernel(overloads=OVERLOADS["directional.observe"], cache=True, nogil=True)
def observe(dyads, r, ends, s, counts, stats, c, j):
    n, b, _ = r.shape
    local = dyads[c, j, 1]
    obs = dyads[c, j, 0]
    raw = worst = longest = components = 0
    donor = child = inherit = shared = other = donated = loss = hand = rare = rare_excess = homo = het = exposure = (
        outside
    ) = 0
    sym = hetero = reverse = 0
    het = obs - dyads[c, j, 3]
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
                    shared += 1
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
                outside += int(not (m0 or m1) and m != n0)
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
    out = np.zeros(47)
    out[:26] = np.array(
        [
            obs / b,
            local / b,
            raw / b,
            (raw - worst) / b,
            float(components),
            longest / b,
            het / w,
            hetero / w,
            sym / w,
            exposure / w,
            reverse / w,
            float(donor),
            float(child),
            float(inherit),
            float(loss),
            float(donated),
            float(other),
            float(hand),
            outside / b,
            rare / b,
            (raw - rare_excess) / b,
            donor / len(ends),
            inherit / (1.0 + donor),
            (donor + 1.0) / (child + 1.0),
            (raw - longest) / b,
            homo / b,
        ]
    )
    for l in range(5):
        out[26 + l] = s[c, l]
        out[31 + l] = stats[l]
        out[36 + l] = s[j, l]
    out[45] = len(ends)
    out[46] = b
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


@kernel(overloads=OVERLOADS["directional.absence"], cache=True, nogil=True)
def absence(d, r, ends, edges, base, trees):
    """Observable exclusion score for every parentless target, positive log-scale support.

    A supplied edge (child, either parent) is a final irreversible direction.  Only
    such directions can remove a candidate from the reverse search. Inputs are
    adjacent-column reduced with matching raw/local missingness. Missing evidence
    returns -100 before risk interpolation.
    """
    n, b, _ = r.shape
    scores = np.full(n, -100.0)
    if b == 0 or n < 4:
        return scores
    s = error_rates(r, ends)
    stats = s.sum(axis=0) / n
    counts = observations(r)
    med = np.empty(n)
    best = np.full(n, 2.0)
    second = np.full(n, 2.0)
    order = np.full((n, n), 2.0)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rate = (d[i, j, 1] / b + 1.0 / b) / (d[i, j, 0] / b + 1.0 / b)
            order[i, j] = rate
            if rate < best[i]:
                second[i] = best[i]
                best[i] = rate
            elif rate < second[i]:
                second[i] = rate
        med[i] = np.median(order[i])
    for c in range(n):
        if edges[c, 0] >= 0:
            continue
        visible = 1.0
        conflict = 1.0
        options = 0
        for j in range(n):
            if j == c or edges[j, 0] == c or edges[j, 1] == c:
                continue
            options += 1
            visible = min(visible, d[c, j, 0] / b)
            conflict = min(conflict, d[c, j, 1] / b)
        if not options or min(visible, conflict) <= 0.0:
            continue
        # Negative fitted directed log odds. Retain the most plausible rival.
        worst = -100.0
        for j in range(n):
            if j == c or edges[j, 0] == c or edges[j, 1] == c:
                continue
            features = observe(d, r, ends, s, counts, stats, c, j)
            features[41] = med[c]
            features[42] = med[j]
            features[43] = second[c] if best[c] == order[c, j] else best[c]
            features[44] = second[j] if best[j] == order[j, c] else best[j]
            worst = max(worst, predict_one(features, base, trees))
        # Sample-mean raw unordered trajectory changes in the reduced panel.
        # A nearly static panel provides little evidence to distinguish a
        # corrupted direct transmission from a genuinely unsampled donor.
        uncertainty = 100.0 * stats[1] + 40.0 * stats[3] + 3.0 * math.exp(-stats[2] * b / 8.0)
        credibility = -math.expm1(-conflict / 0.035) * s[c, 4] * visible
        if credibility > 0:
            scores[c] = max(-100.0, -worst - uncertainty + math.log(credibility))
    return scores
