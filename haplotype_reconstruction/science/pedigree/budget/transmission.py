"""Unordered diploid transmission features for donor and absence comparisons.

Raw IDs only index a component axis. Both flanks must distinguish a change,
and both must affirm a match. The loops reuse flat table row offsets so the
same pair values can support all assignments without repeated tuple unpacking.
"""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import EVIDENCE, OVERLOADS
from .parameters import D_INCOMPATIBLE, D_KNOWN, X_SINGLE_DONOR, X_SINGLE_RUNNER, X_SINGLE_SCORE
from .similarity import conflict


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def change(evidence, p, k, x, y):
    """Two distinguishable flanks are required to support a change of copy."""
    return min(conflict(evidence, p, x, y), conflict(evidence, k, x, y))


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def genotype_change(evidence, p, k, x, y, a, b):
    """Both possible correspondences between unphased pairs must conflict."""
    return genotype_change_at(evidence[0], evidence[1], evidence[2], p, k, x, y, a, b)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def genotype_change_at(offsets, widths, u, p, k, x, y, a, b):
    """Use the scan's already unpacked evidence arrays in the inner dyad loop."""
    width = widths[k]
    pre, cur = offsets[p], offsets[k]
    i0, i1 = x * width + a, x * width + b
    j0, j1 = y * width + a, y * width + b
    return min(
        max(min(u[pre + i0], u[cur + i0]), min(u[pre + j1], u[cur + j1])),
        max(min(u[pre + i1], u[cur + i1]), min(u[pre + j0], u[cur + j0])),
    )


@kernel(overloads=f"{EVIDENCE}, i64*6", cache=True, nogil=True)
def genotype_match(evidence, p, k, x, y, a, b):
    offsets, widths, u, q = evidence
    width = widths[k]
    pre, cur = offsets[p], offsets[k]
    i0, i1 = x * width + a, x * width + b
    j0, j1 = y * width + a, y * width + b
    z0 = min(q[pre + i0] - u[pre + i0], q[cur + i0] - u[cur + i0])
    z1 = min(q[pre + i1] - u[pre + i1], q[cur + i1] - u[cur + i1])
    w0 = min(q[pre + j0] - u[pre + j0], q[cur + j0] - u[cur + j0])
    w1 = min(q[pre + j1] - u[pre + j1], q[cur + j1] - u[cur + j1])
    return max(min(z0, w1), min(z1, w0))


@kernel(overloads=f"{EVIDENCE}, i64*10", cache=True, nogil=True)
def _same_change(evidence, p, k, x, y, a, b, px, py, pa, pb):
    """Shared signed change iff (child_new + donor_old) matches (child_old + donor_new).

    Select which two of four copies match the new child pair. Each comparison
    maximizes over the two within-pair orderings, covering all 24 bijections.
    """
    right = (px, py, a, b)
    best = 0.0
    conflict_mass = 1.0
    offsets, widths, u, q = evidence
    width = widths[k]
    pre, cur = offsets[p], offsets[k]
    for i in range(4):
        for j in range(i):
            h = 0
            while h == i or h == j:
                h += 1
            other = 6 - i - j - h
            joint = 1.0
            failure = 0.0
            for pair in range(2):
                one, two = (x, y) if pair == 0 else (pa, pb)
                r, s = (right[i], right[j]) if pair == 0 else (right[h], right[other])
                i0, i1 = one * width + r, one * width + s
                j0, j1 = two * width + r, two * width + s
                u0, u1 = min(u[pre + i0], u[cur + i0]), min(u[pre + i1], u[cur + i1])
                v0, v1 = min(u[pre + j0], u[cur + j0]), min(u[pre + j1], u[cur + j1])
                z0 = min(q[pre + i0] - u[pre + i0], q[cur + i0] - u[cur + i0])
                z1 = min(q[pre + i1] - u[pre + i1], q[cur + i1] - u[cur + i1])
                w0 = min(q[pre + j0] - u[pre + j0], q[cur + j0] - u[cur + j0])
                w1 = min(q[pre + j1] - u[pre + j1], q[cur + j1] - u[cur + j1])
                joint = min(joint, max(min(z0, w1), min(z1, w0)))
                failure = max(failure, min(max(u0, v1), max(u1, v0)))
            best = max(best, joint)
            conflict_mass = min(conflict_mass, failure)
    return best, conflict_mass


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _switch_intervals(u, q, width, pre, cur, a, b, x, y):
    """Upper endpoints of two switches and lower endpoints of the two stable copies and a handoff."""
    i, j = a * width + x, b * width + y
    d = min(u[pre + i], u[cur + i])
    r = min(u[pre + j], u[cur + j])
    sd = 1.0 - min(q[pre + i] - u[pre + i], q[cur + i] - u[cur + i])
    sr = 1.0 - min(q[pre + j] - u[pre + j], q[cur + j] - u[cur + j])
    i, j = a * width + y, b * width + x
    crossed = max(
        min(q[pre + i] - u[pre + i], q[cur + i] - u[cur + i]),
        min(q[pre + j] - u[pre + j], q[cur + j] - u[cur + j]),
    )
    return d, r, sd, sr, 1.0 - crossed


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _record_hit(offsets, widths, u, q, raw, c, k, state, size, lo, hi, order, v, events, count):
    """Overwrite only the resolutions of this forced assignment.

    State rows hold the exclusive stop, previous bin, and which of the two
    child tracks was donated (2 for equally plausible orders). No partitions
    cross a component. The endpoints are from U or 1-M and hence bounded by
    the finite set of representable direct-channel d,s pairs.
    """
    width, cur = widths[k], offsets[k]
    first = 0
    lower = 0.0
    while state[first, 0] <= lo:
        lower = state[first, 0]
        first += 1
    insert = first + int(lower < lo)
    last = first
    target = raw[c, k, 0 if order == 2 else order]
    other = raw[c, k, 1 if order == 2 else 1 - order]
    lower = lo
    while True:
        upper = min(hi, state[last, 0])
        p = np.int64(state[last, 1])
        if p >= 0:
            previous = np.int64(state[last, 2])
            old_first = raw[c, p, 0 if previous == 2 else previous]
            old_second = raw[c, p, 1 if previous == 2 else 1 - previous]
            # In a tied order the child tracks already agree at one
            # endpoint, which rules out a detectable switch between them.
            if (old_first == target and old_second == other) or (
                (previous == 2 or order == 2) and old_first == other and old_second == target
            ):
                if state[last, 0] >= hi:
                    break
                lower = upper
                last += 1
                continue
            n_old = 2 if previous == 2 else 1
            n_new = 2 if order == 2 else 1
            weight = 1.0 / (n_old * n_new)
            for m in range(n_old):
                prev_track = m if n_old == 2 else previous
                a = raw[c, p, prev_track]
                b = raw[c, p, 1 - prev_track]
                for j in range(n_new):
                    track = j if n_new == 2 else order
                    x = raw[c, k, track]
                    y = raw[c, k, 1 - track]
                    if a == x and b == y:
                        continue
                    d, r, sd, sr, hand = _switch_intervals(u, q, width, offsets[p], cur, a, b, x, y)
                    v[13] += weight * max(0.0, min(upper, d, r) - lower)
                    dl, dh = max(lower, sr), min(upper, d)
                    rl, rh = max(lower, sd), min(upper, r)
                    v[14] += weight * max(0.0, dh - dl)
                    v[15] += weight * max(0.0, rh - rl)
                    if events is not None and (dh > dl or rh > rl):
                        # The two unilateral events are mutually exclusive:
                        # d <= sd and r <= sr. Record only transitions where
                        # at least one order can change component survival.
                        if count >= len(events):
                            larger = np.empty((2 * count, 9))
                            larger[:count] = events
                            events = larger
                        events[count, 0] = dl if dh > dl else rl
                        events[count, 1] = dh if dh > dl else rh
                        events[count, 2] = p
                        events[count, 3] = k
                        events[count, 4] = m
                        events[count, 5] = j
                        events[count, 6] = 1.0 / n_old
                        events[count, 7] = 1.0 / n_new
                        events[count, 8] = 0 if dh > dl else 1
                        count += 1
                    v[16] += weight * max(0.0, min(upper, d, r) - max(lower, hand))
        if state[last, 0] >= hi:
            break
        lower = upper
        last += 1
    # Keep both unaffected flanks. Overwriting the centre adds at most two
    # endpoints for a unique order and one for the homozygous interval.
    tail = last + int(state[last, 0] == hi)
    shift = insert + 1 - tail
    if shift > 0:
        for t in range(size - 1, tail - 1, -1):
            for j in range(3):
                state[t + shift, j] = state[t, j]
    elif shift < 0:
        for t in range(tail, size):
            for j in range(3):
                state[t + shift, j] = state[t, j]
    if insert > first:
        state[first, 0] = lo
    state[insert, 0] = hi
    state[insert, 1] = k
    state[insert, 2] = order
    return size + shift, events, count


@kernel(overloads="f64[2], i64*2", cache=True, nogil=True)
def _component_probability(events, count, side):
    """Integrate P(at least one unilateral change), allowing ambiguous copy order.

    For each resolution, propagate joint survival and last order probabilities.
    At an intervening forced bin with no possible unilateral change both orders
    simply regain their prior weights. Only events that can alter survival need
    revisiting. Each successive resolution reaches a distinct channel endpoint.
    """
    probability = z = 0.0
    while z < 1.0:
        stop = 1.0
        last = -1
        left = 1.0
        right = before_l = before_r = 0.0
        for i in range(count):
            if events[i, 8] != side or events[i, 1] <= z:
                continue
            if events[i, 0] > z:
                stop = min(stop, events[i, 0])
                continue
            stop = min(stop, events[i, 1])
            p, k = np.int64(events[i, 2]), np.int64(events[i, 3])
            if last != k:
                alive = left + right
                if p == last:
                    before_l, before_r = left, right
                else:
                    before_l = alive * events[i, 6]
                    before_r = alive - before_l
                left = alive * events[i, 7]
                right = alive - left
                last = k
            removed = (before_l if events[i, 4] == 0 else before_r) * events[i, 7]
            if events[i, 5] == 0:
                left -= removed
            else:
                right -= removed
        probability += (stop - z) * (1.0 - left - right)
        z = stop
    return probability


@kernel(overloads=f"i16[3], i64[1], {EVIDENCE}, i64*2, f64[2]*4", cache=True, nogil=True)
def trajectory(raw, ends, evidence, c, j, rare_c, rare_j, runs, hits):
    """Shared raw moments for a dyad. Last nine entries are directional diagnostics."""
    offsets, widths, u, q = evidence
    v = np.zeros(37)
    # Only named dyads need component probabilities. At most two interval
    # updates per bin, each adding at most three segments. Every overwritten
    # segment emits ≤4 order events, so the growing buffer is linear in span.
    events = np.empty((0 if len(runs) else len(hits) // 3, 9))
    lo = 0
    for hi in ends:
        prev = np.int64(-1)
        px = py = pa = pb = np.int64(-1)
        hits[0, 0] = 1.0
        hits[0, 1] = -1.0
        hit_count = np.int64(1)
        count = np.int64(0)
        clear = shared = 0.0
        total_forced = prefix = worst = total = 0.0
        n_seen = 0
        for k in range(lo, hi):
            x, y = np.int64(raw[c, k, 0]), np.int64(raw[c, k, 1])
            a, b = np.int64(raw[j, k, 0]), np.int64(raw[j, k, 1])
            if min(x, y, a, b) < 0:
                continue
            # Reuse the same eight direct observations for every dyad clause.
            offset, width = offsets[k], widths[k]
            i = offset + width * x
            z = offset + width * y
            xa, xb = u[i + a], u[i + b]
            ya, yb = u[z + a], u[z + b]
            bad_l, bad_r = min(xa, xb), min(ya, yb)
            bad = min(bad_l, bad_r)
            ma, mb = q[i + a] - xa, q[i + b] - xb
            na, nb = q[z + a] - ya, q[z + b] - yb
            left, right = max(ma, mb), max(na, nb)
            good = max(left, right)
            if bad + good <= 0.0:
                continue
            donor = offset + width * a + b
            het = u[donor]
            child_het = u[i + y]
            homo = q[i + y] - child_het
            v[0] += good + bad
            v[1] += bad
            v[2] += max(min(ma, nb), min(mb, na))
            v[3] += min(het, bad) + max(0.0, het + good - 1.0)
            v[4] += min(child_het, bad) + max(0.0, child_het + good - 1.0)
            if prev >= 0:
                # Identical lookup keys necessarily have zero cost, so no
                # transition table is needed on constant stretches of paint.
                dc = 0.0 if x == px and y == py else genotype_change(evidence, prev, k, x, y, px, py)
                dp = 0.0 if a == pa and b == pb else genotype_change(evidence, prev, k, a, b, pa, pb)
                v[10] += dp
                v[11] += dc
                both = min(dc, dp)
                if both > 0.0:
                    same, distinct = _same_change(evidence, prev, k, x, y, a, b, px, py, pa, pb)
                    agreement = max(0.0, both + same - 1.0)
                    v[6] += agreement
                    v[12] += min(both, distinct)
                    shared = max(shared, agreement)
                if dc > both:
                    stable = genotype_match(evidence, prev, k, a, b, pa, pb)
                    v[7] += max(0.0, dc + stable - 1.0)
                if dp > both:
                    stable = genotype_match(evidence, prev, k, x, y, px, py)
                    v[8] += max(0.0, dp + stable - 1.0)
            prev, px, py, pa, pb = k, x, y, a, b

            # A unique, distinguishable donation fixes the other copy.
            # A homozygous match supports both orders symmetrically.
            only_x = max(0.0, left + min(bad_r, child_het) - 1.0)
            only_y = max(0.0, right + min(bad_l, child_het) - 1.0)
            either = min(good, homo)
            mass = only_x + only_y + either
            if mass > 0.0:
                if only_y > 0.0:
                    order = np.int64(1)
                    lower, upper = 1.0 - right, min(bad_l, child_het)
                else:
                    order = np.int64(0)
                    lower, upper = 1.0 - left, min(bad_r, child_het)
                v[5] += mass
                clear = max(clear, mass)
                total_forced += mass
                if len(runs):
                    if lower < upper:
                        hit_count, _, _ = _record_hit(
                            offsets, widths, u, q, raw, c, k, hits, hit_count, lower, upper, order, v, None, 0
                        )
                    if either > 0.0:
                        hit_count, _, _ = _record_hit(
                            offsets,
                            widths,
                            u,
                            q,
                            raw,
                            c,
                            k,
                            hits,
                            hit_count,
                            1.0 - either,
                            1.0,
                            np.int64(2),
                            v,
                            None,
                            0,
                        )
                else:
                    if lower < upper:
                        hit_count, events, count = _record_hit(
                            offsets, widths, u, q, raw, c, k, hits, hit_count, lower, upper, order, v, events, count
                        )
                    if either > 0.0:
                        hit_count, events, count = _record_hit(
                            offsets,
                            widths,
                            u,
                            q,
                            raw,
                            c,
                            k,
                            hits,
                            hit_count,
                            1.0 - either,
                            1.0,
                            np.int64(2),
                            v,
                            events,
                            count,
                        )
            if len(runs):
                total += bad
                worst = max(worst, bad)
                # Conflict extends the tract, affirmative support stops it,
                # and missing mass bridges without adding a bin. Keep the
                # left expectation *before* this pivot for the reverse pass.
                keep = 1.0 - good
                runs[n_seen, 0] = prefix
                runs[n_seen, 1] = keep
                runs[n_seen, 2] = bad
                n_seen += 1
                prefix = keep * prefix + bad
                v[31] += only_x + only_y
                v[32] += max(0.0, max(ma, na) + min(het, xb, yb) - 1.0)
                v[32] += max(0.0, max(mb, nb) + min(het, xa, ya) - 1.0)
                v[33] += min(bad, het)
                v[34] += min(bad, max(rare_c[k, 0], rare_j[k, 0]))
                v[35] += min(bad, max(rare_c[k, 1], rare_j[k, 1]))
                v[36] += max(0.0, bad + max(homo, q[donor] - het) - 1.0)
        # At each observed pivot maximize the expected conflict count in
        # its tract. Conditional on no match there, both flanks contribute.
        # Bin measurements are independent for this tract summary. Exact
        # observations recover the longest contiguous incompatible run.
        suffix = 0.0
        for t in range(n_seen - 1, -1, -1):
            keep = runs[t, 1]
            bad = runs[t, 2]
            v[30] = max(v[30], bad + keep * (runs[t, 0] + suffix))
            suffix = keep * suffix + bad
        if count:
            v[17] += _component_probability(events, count, np.int64(0))
            v[21] += _component_probability(events, count, np.int64(1))
        v[18] += clear
        v[19] += shared
        v[20] += total_forced / max(hi - lo, 1)
        v[28] = max(v[28], total)
        v[29] += worst
        lo = hi
    return v


@kernel(overloads=OVERLOADS["scan.metrics"], cache=True, nogil=True)
def metrics(x, d, raw, ends, evidence, c, a):
    """Unphased dosage and transition evidence, plus competing peer support."""
    if a < 0 or raw.shape[1] == 0:
        return np.zeros(28)
    b = raw.shape[1]
    empty = np.empty((0, 0))
    start = span = 0
    for end in ends:
        span = max(span, end - start)
        start = end
    hits = np.empty((3 * span + 1, 3))
    v = trajectory(raw, ends, evidence, c, a, empty, empty, empty, hits)[:28].copy()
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
