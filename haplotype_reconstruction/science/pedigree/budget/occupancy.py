"""Soft evidence that intact source copies recur in the observed panel."""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS


@kernel(overloads=OVERLOADS["occupancy.occupancy"], cache=True, nogil=True)
def occupancy(raw, ends):
    n, b, _ = raw.shape
    if b == 0 or n == 0:
        return np.zeros(n), np.zeros(n)
    modes = np.empty((n, 2), np.int64)
    width = max(int(raw.max()) + 1, 1)
    counts = np.zeros(width * width, np.int64)
    together = np.zeros((n, n))
    available = np.zeros((n, n))
    used = np.zeros(n)
    dev = np.zeros(n)
    first = 0
    for end in ends:
        for i in range(n):
            total = 0
            hi = 0
            top = -1
            for j in range(first, end):
                u, v = raw[i, j]
                if min(u, v) < 0:
                    continue
                key = min(u, v) * width + max(u, v)
                total += 1
                counts[key] += 1
                if counts[key] > hi:
                    hi = counts[key]
                    top = key
                elif counts[key] == hi:
                    top = -1
            counts.fill(0)
            used[i] += total
            dev[i] += total - hi
            # A tied mode cannot certify that two donors carry different copies.
            modes[i, 0] = top // width if top >= 0 else -1
            modes[i, 1] = top % width if top >= 0 else -1
            if total == 0:
                modes[i, 0] = -2
        for i in range(n):
            a, b0 = modes[i]
            if a == -2:
                continue
            for j in range(i + 1):
                p, q = modes[j]
                if p == -2:
                    continue
                available[i, j] += end - first
                same = (a == b0) if j == i else (a == p or a == q or b0 == p or b0 == q)
                if same or a < 0 or p < 0:
                    together[i, j] += end - first
        first = end
    flat = used / b * np.exp(-25 * dev / np.maximum(used, 1.0))
    reuse = np.zeros(n)
    for i in range(n):
        for j in range(i + 1):
            w = flat[i] if i == j else flat[i] * flat[j]
            val = w * (together[i, j] / max(available[i, j], 1.0)) ** 4
            if val > reuse[i]:
                reuse[i] = val
            if j < i and val > reuse[j]:
                reuse[j] = val
    return flat, reuse
