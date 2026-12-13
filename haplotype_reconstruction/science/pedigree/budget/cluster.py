"""Sibling support and local dosage alone, for unobserved-parent hypotheses."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS


@kernel(overloads=OVERLOADS["cluster.signatures"], cache=True, nogil=True)
def signatures(r, ends):
    n, b, _ = r.shape
    k = max(1, int(np.max(r)) + 1)
    pairs = np.zeros((k, k), np.int32)
    count = np.zeros(k, np.int32)
    moments = np.zeros((n, 18))
    # For a simple sibship, apparent donor genotypes may be depleted or
    # over-represented relative to the otherwise common segregating products.
    for j in range(b):
        count.fill(0)
        pairs.fill(0)
        m = 0
        for i in range(n):
            x, y = r[i, j]
            if min(x, y) < 0:
                continue
            m += 1
            pairs[min(x, y), max(x, y)] += 1
            count[x] += 1
            count[y] += 1
        if m < 3:
            continue
        norm = 1.0 / (m - 1.0)
        diversity = 0.0
        concentration = 0.0
        for q in range(k):
            if count[q] > 0:
                diversity -= count[q] / (2 * m) * math.log(count[q] / (2 * m))
                concentration += (count[q] / (2 * m)) ** 2
        for i in range(n):
            x, y = r[i, j]
            if min(x, y) < 0:
                continue
            copies = pairs[min(x, y), max(x, y)] - 1
            freq = copies * norm
            saturation = (count[x] - 1 - int(x == y)) * norm * 0.5
            low = (count[y] - 1 - int(x == y)) * norm * 0.5
            rarity = min(saturation, low)
            m0 = moments[i]
            m0[0] += 1
            m0[1] += int(copies == 0)
            m0[2] += math.exp(-20.0 * freq)
            m0[3] += freq
            m0[4] += freq * freq
            m0[5] += math.exp(-20.0 * rarity)
            m0[6] += int(rarity <= 0)
            m0[7] += rarity
            m0[8] += max(saturation, low)
            m0[9] += int(x == y)
            m0[10] += diversity
            m0[11] += concentration
            deficit = max(0.0, saturation * low * (1.0 if x == y else 2.0) - freq)
            m0[12] += deficit
            m0[13] += deficit**2
            m0[14] += int(copies == 0) * rarity
            m0[15] += (1 + copies) / (1.0 + m)
            m0[16] += math.log((1.0 + copies) / (1.0 + (m - 1) * saturation * low))
            m0[17] += int(x != y) * freq
    for i in range(n):
        moments[i, 1:] /= max(1.0, moments[i, 0])
        moments[i, 0] /= b
    return moments


@kernel(overloads=OVERLOADS["cluster.describe"], cache=True, nogil=True)
def describe(d, r, ends, edges, h):
    n, b, _ = r.shape
    m = signatures(r, ends)
    x = np.zeros((n, 12))
    y = np.zeros((n, n, 13))
    for i in range(n):
        maxchg = 0.0
        for j in range(n):
            if i == j:
                continue
            v = d[i, j, 0]
            q = y[i, j]
            coverage = v / b
            conflict = d[i, j, 1] / max(1, v)
            q[0] = conflict
            q[1] = (d[i, j, 1] - d[i, j, 7]) / b
            q[2] = d[i, j, 7] / max(1, v)
            q[3] = coverage
            q[4] = d[i, j, 2] / max(1, v)
            q[5] = d[i, j, 3] / max(1, v)
            q[6] = d[i, j, 4] / max(1, v)
            q[7] = d[i, j, 5] / h
            q[8] = (d[j, i, 5] - d[i, j, 5]) / h
            q[9] = d[i, j, 6] / h
            q[10] = d[j, i, 6] / h
            q[11] = q[9] - q[10]
            q[12] = math.exp(-40.0 * conflict) * coverage
            maxchg = max(maxchg, d[j, i, 5])
            x[i, 0] += q[0]
            x[i, 1] += q[4]
            x[i, 2] += q[12]
            x[i, 3] += q[0] ** 2
            x[i, 4] += q[4] ** 2
            x[i, 5] += q[12] ** 2
            x[i, 6] += q[3]
            x[i, 7] = max(x[i, 7], q[0])
            x[i, 8] = max(x[i, 8], q[4])
            x[i, 9] = max(x[i, 9], q[12])
            x[i, 10] += q[9] + q[10]
        x[i, :7] /= n - 1
        x[i, 10] /= n - 1
        x[i, 11] = maxchg / h
    z = np.zeros((n, 99))
    allmean = m.sum(axis=0) / n
    for i in range(n):
        z[i, 0:18] = m[i]
        z[i, 18:30] = x[i]
        z[i, 30:48] = allmean
        for j in range(12):
            z[i, 48 + j] = np.max(x[:, j])
        z[i, 60] = h
        z[i, 61] = np.mean(x[:, 11])
        z[i, 62] = np.mean(x[:, 0])
        z[i, 63] = np.mean(x[:, 1])
        z[i, 64] = np.mean(x[:, 2])
        best = 2.0
        second = 2.0
        top = -1
        weak = 0.0
        near = 0.0
        support = 0.0
        least = 1.0
        gate = 1.0
        for j in range(n):
            if i == j or edges[j, 0] == i or edges[j, 1] == i:
                continue
            q = y[i, j]
            if q[3] <= 0:
                gate = 0.0
                continue
            # Small cost at low coverage. Ties are compared symmetrically.
            value = (d[i, j, 1] + 0.5) / (d[i, j, 0] + 1.0)
            if value < best:
                second = best
                best = value
                top = j
            elif value < second:
                second = value
            least = min(least, q[1])
            weak = max(weak, q[12] * x[j, 2])
            near += q[12]
            support += q[12] * x[j, 2]
        z[i, 65] = best
        z[i, 66] = second
        z[i, 67] = weak
        z[i, 68] = near / max(1, n - 1)
        z[i, 69] = support / max(0.01, near)
        z[i, 70] = least
        z[i, 71] = min(1.0, max(0.0, 1.0 - np.mean(x[:, 9])))
        if top >= 0 and best < second:
            z[i, 72:85] = y[i, top]
            z[i, 85:97] = x[top]
        z[i, 97] = max(m[:, 2])
        z[i, 98] = int(top >= 0 and gate > 0 and edges[i, 0] < 0)
    return z
