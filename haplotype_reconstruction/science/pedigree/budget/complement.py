from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS


@kernel(overloads=OVERLOADS["complement.spread"], cache=True, nogil=True)
def spread(raw, ends, c, a, edges):
    # Can we still exclude every possible complement on the remaining
    # raw components after setting aside that rival's worst component?
    least = raw.shape[1]
    checked = 0
    for j in range(len(raw)):
        if j == c or j == a or edges[j, 0] == c or edges[j, 1] == c:
            continue
        checked += 1
        total = worst = lo = 0
        for hi in ends:
            partial = 0
            for k in range(lo, hi):
                p, q = raw[c, k]
                m, n = raw[a, k]
                u, v = raw[j, k]
                if min(p, q, m, n, u, v) < 0:
                    continue
                l = p == m or p == n
                r = q == m or q == n
                if not (l or r):
                    continue
                if l and (q == u or q == v):
                    continue
                if r and (p == u or p == v):
                    continue
                partial += 1
            total += partial
            worst = max(worst, partial)
            lo = hi
            if total - worst >= least:
                break
        least = min(least, total - worst)
        if not least:
            break
    if checked == 0:
        return 0
    return least
