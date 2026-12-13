"""Development evidence for complete zero and single claims, given surviving exact pairs."""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .absence import evidence0
from .single_rank import rank

COLUMNS = (
    "least mass peer_error change_relative origin coverage unrelated_peer hetero repeated "
    "pair_error pair_gap reversal pair_overlap longest strength direction joint_min joint_overlap "
    "single_error single_run single_coverage single_shared single_exposed single_switch reverse_switch "
    "delta single_change single_ratio family_votes single_weight runner reverse_score orientation "
    "flat_source panel_reuse direct_G "
    "d1_error d1_spread d1_longest d1_coverage d1_same d1_donor_change d1_orientation d1_forcing d1_homo "
    "d2_error d2_spread d2_longest d2_coverage d2_same d2_donor_change d2_orientation d2_forcing d2_homo "
    "d3_error d3_spread d3_longest d3_coverage d3_same d3_donor_change d3_orientation d3_forcing d3_homo "
    "noise breadth opposite other_count change_origin"
).split()
assert len(COLUMNS) == 68


@kernel(overloads=OVERLOADS["secondary.nonpair"], cache=True, nogil=True)
def nonpair(x, p, d, h, b, flat, reuse, co, e, block, s):
    n = len(p)
    v = np.zeros((n, 68))
    z = evidence0(x, d, b, h, e)
    allowed = np.zeros((n, 2), np.bool_)
    near = np.empty(4)
    index = np.empty(4, np.int32)
    for c in range(n):
        if block[c] or e[c, 0] >= 0:
            continue
        near[:] = 2.0
        index[:] = -1
        checked = 0
        median_noise = 0.0
        mean_error = 0.0
        overlap = 1.0
        close = 0.0
        viable = True
        for j in range(n):
            if j == c or c == e[j, 0] or c == e[j, 1]:
                continue
            use = d[c, j, 0]
            if use == 0:
                viable = False
                break
            checked += 1
            median_noise += d[c, j, 5] / h
            overlap = min(overlap, use / b)
            mean_error += d[c, j, 1] / use
            rate = (d[c, j, 1] + 0.5) / (use + 1.0)
            close += np.exp(-40 * rate)
            for k in range(4):
                # Equal smoothed rates can correspond to different raw
                # fractions. Order such values by observed bin count. The
                # identity-bearing fields of tied neighbors stay suppressed.
                if rate < near[k] or (rate == near[k] and index[k] >= 0 and use > d[c, index[k], 0]):
                    for u in range(3, k, -1):
                        near[u] = near[u - 1]
                        index[u] = index[u - 1]
                    near[k] = rate
                    index[k] = j
                    break
        if not viable or checked < 3:
            continue
        allowed[c, 0] = True
        a = int(x[c, 78])
        u = x[c]
        allowed[c, 1] = a >= 0 and u[93] > u[96] and e[a, 0] != c and e[a, 1] != c
        y = v[c]
        y[0] = z[c, 0]
        y[1] = u[25]
        y[2] = u[32]
        y[3] = z[c, 3] / (1.0 + u[75])
        y[4] = h
        y[5] = u[50]
        y[6] = u[30]
        y[7] = u[28]
        y[8] = np.sqrt(max(0.0, z[c, 1])) * z[c, 0] * np.exp(-90 * z[c, 2])
        y[9] = u[0]
        y[10] = u[1]
        y[11] = u[2]
        y[12] = u[14]
        y[13] = u[12]
        y[14] = s[c]
        y[15] = u[42] + u[45]
        y[16] = co[c, 0]
        y[17] = co[c, 1]
        for it, f in enumerate((80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 92, 93, 96, 97, 98)):
            y[18 + it] = u[f]
        y[33] = flat[a] if a >= 0 else 0.0
        y[34] = reuse
        y[35] = rank(u, h, y[16], y[17], y[22], y[27]) / (1.0 + (reuse / 0.45) ** 4 * (1.0 + 10.0 * y[33]))
        if not allowed[c, 1]:
            y[16:34] = 0.0
            y[35] = 0.0
        for k in range(3):
            j = index[k]
            q = d[c, j]
            g = d[j, c]
            r = 36 + 9 * k
            y[r] = q[1] / q[0]
            y[r + 1] = (q[1] - q[7]) / b
            y[r + 2] = q[7] / q[0]
            y[r + 3] = q[0] / b
            y[r + 4] = q[2] / q[0]
            y[r + 5] = q[5]
            y[r + 6] = q[6] - g[6]
            y[r + 7] = q[6]
            y[r + 8] = q[3] / q[0]
            # Avoid row-order information if the comparator has tied rivals.
            if (k > 0 and near[k] == near[k - 1]) or (k < 3 and near[k] == near[k + 1]):
                y[r + 1 : r + 9] = 0.0
        y[63] = median_noise / checked
        y[64] = overlap
        y[65] = mean_error / checked
        y[66] = close / checked
        y[67] = z[c, 3] / h
    return v, allowed
