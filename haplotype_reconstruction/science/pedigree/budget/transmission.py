"""Independent component dynamic observations on unphased raw trajectory labels."""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import D_INCOMPATIBLE, D_KNOWN, X_SINGLE_DONOR, X_SINGLE_RUNNER, X_SINGLE_SCORE

EXTRA = (
    "support raw_error shared parent_het focal_het usable inherited free inherited_reverse "
    "free_reverse donor_change child_change both_adjust simultaneous parent_only residual bothforced "
    "forced_chrom clear_chrom inherited_chrom coverage_chrom residual_chrom orphan overlap_sibling "
    "incoming outgoing repeated partners "
).split()


@kernel(overloads=OVERLOADS["transmission.metrics"], cache=True, nogil=True)
def metrics(x, d, raw, ends, c, a):
    v = np.zeros(28)
    b = len(raw[c])
    if a < 0 or b == 0:
        return v
    lo = 0
    for hi in ends:
        u = z = iw = 0
        agree = 0
        olda = oldb = oldx = oldy = prev = res = -1
        for j in range(lo, hi):
            m, n = raw[a, j]
            p, q = raw[c, j]
            if min(m, n, p, q) < 0:
                continue
            left = np.int64(min(m, n))
            right = np.int64(max(m, n))
            x0 = np.int64(min(p, q))
            x1 = np.int64(max(p, q))
            ax = x0 == left or x0 == right
            ay = x1 == left or x1 == right
            v[0] += 1
            v[1] += int(not (ax or ay))
            v[2] += int(left == x0 and right == x1)
            v[3] += int(left != right)
            v[4] += int(x0 != x1)
            if olda >= 0:
                pchange = olda != left or oldb != right
                cchange = oldx != x0 or oldy != x1
                v[10] += int(pchange)
                v[11] += int(cchange)
                if pchange and cchange:
                    # Same change if subtracting the old unordered labels from the
                    # new ones gives the same difference in both individuals.
                    exact = True
                    for key in (olda, oldb, left, right, oldx, oldy, x0, x1):
                        if int(left == key) + int(right == key) - int(olda == key) - int(oldb == key) != int(
                            x0 == key
                        ) + int(x1 == key) - int(oldx == key) - int(oldy == key):
                            exact = False
                            break
                    v[6] += int(exact)
                    v[12] += int(not exact)
                    agree += int(exact)
                elif pchange:
                    v[8] += 1
                elif cchange:
                    v[7] += 1
            if ax or ay:
                if ax != ay or x0 == x1:
                    given = x0 if ax else x1
                    other = x1 if ax else x0
                    u += 1
                    v[5] += 1
                    if prev >= 0:
                        if given != prev and other != res:
                            v[13] += 1
                            if given == res or other == prev:
                                v[16] += 1
                        elif given != prev:
                            v[14] += 1
                            z += 1
                        elif other != res:
                            v[15] += 1
                            iw += 1
                    prev = given
                    res = other
            olda, oldb, oldx, oldy = left, right, x0, x1
        v[17] += int(z > 0)
        v[18] += int(u > 0)
        v[19] += int(agree > 0)
        v[20] += u / max(hi - lo, 1)
        v[21] += int(iw > 0)
        lo = hi
    obs = v[0]
    v[0] = obs / max(1, b)
    obs_denom = max(1.0, obs)
    for k in range(1, 6):
        v[k] /= obs_denom
    peer_denom = max(1, len(x) - 2)
    for j in range(len(x)):
        if j == c or j == a:
            continue
        val = np.exp(-45 * d[c, j, D_INCOMPATIBLE] / max(1, d[c, j, D_KNOWN])) * d[c, j, D_KNOWN] / max(1, b)
        va = np.exp(-45 * d[a, j, D_INCOMPATIBLE] / max(1, d[a, j, D_KNOWN])) * d[a, j, D_KNOWN] / max(1, b)
        v[22] += val * (1.0 - va)
        v[23] += val * va
        if x[j, X_SINGLE_DONOR] == c:
            v[25] += x[j, X_SINGLE_SCORE] - x[j, X_SINGLE_RUNNER]
        if x[j, X_SINGLE_DONOR] == a:
            v[26] += x[j, X_SINGLE_SCORE] - x[j, X_SINGLE_RUNNER]
        if d[a, j, D_KNOWN] > 0:
            v[27] += va
    v[22] /= peer_denom
    v[23] /= peer_denom
    v[24] = x[a, X_SINGLE_SCORE] - x[a, X_SINGLE_RUNNER]
    v[25] /= peer_denom
    v[26] /= peer_denom
    v[27] /= peer_denom
    return v
