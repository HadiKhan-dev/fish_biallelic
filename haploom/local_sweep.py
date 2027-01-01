"""Ordered local copying in stationary-density coordinates."""

import math

import numpy as np
from numba import literally, njit


# Independent samples share one panel and map. Contiguous vectors let
# LLVM pack the two sweeps within each budgeted sample batch.
# A 32-sample tile reduced padding and working state on the measured
# 116–320 sample blocks, retaining a multiple of the native vector size.
_LANES = 32
# Ignore numerical noise at an uninformative bit or exact carrier tie.
VOTE_TOLERANCE = 1.e-10


# When two log masses are this far apart the smaller contributes less
# than machine epsilon of the larger. The two copy orders often match
# to this precision on long plateaus. Avoid transcendental operations
# at both limits, preserving impossible events exactly.
_EPS = np.finfo(np.float64).eps
_LOG_EPS = math.log(_EPS)
_LOG_TWO = math.log(2.)


def _log_tail():
    """Taylor coefficients of g(x) = log(1 + exp(-x)) at eighths.

    With p = -g' the recurrence p' = p² - p gives all ten derivatives.
    On a disk of radius π/2, |p| ≤ 1 since Re(exp(z)) ≥ 0. For the
    nearest knot |t| ≤ 1/16. Integrating the Cauchy tail bounds the
    truncation by (1/16)r¹⁰/(11(1-r)) < 6e-17, r = 1/(8π).
    """
    x = np.arange(math.ceil(-8*_LOG_EPS) + 1, dtype=float) / 8
    p = np.empty((len(x), 10))
    p[:, 0] = 1. / (1. + np.exp(x))
    for n in range(9):
        square = np.sum(p[:, :n+1] * p[:, n::-1], axis=1)
        p[:, n+1] = (square - p[:, n]) / (n+1)
    return np.column_stack([np.log1p(np.exp(-x)), -p / np.arange(1, 11)])


_LOG_TAIL = _log_tail()


@njit(inline="always")
def _add(a, b, linear):
    if linear:
        return a + b
    hi = max(a, b)
    gap = hi - min(a, b)
    if not math.isfinite(hi) or gap > -_LOG_EPS:
        return hi
    if gap <= _EPS:
        return hi + _LOG_TWO
    i = int(8*gap + .5)
    t = gap - i/8
    value = _LOG_TAIL[i, 10]
    for j in range(9, -1, -1):
        value = _LOG_TAIL[i, j] + t*value
    return hi + value


@njit(inline="always")
def _mul(a, b, linear):
    return a * b if linear else a + b


@njit(inline="always")
def _prob(a, total, linear):
    return a / total if linear else math.exp(a - total)


@njit(inline="always")
def _log(a, linear):
    return math.log(a) if linear else a


@njit(inline="always")
def _mix_orders(keep, swap, x, y, linear):
    return _add(_mul(keep, x, linear), _mul(swap, y, linear), linear)


@njit(nogil=True)
def _outside(ends, starts, outside, size, linear):
    """Complete the mass excluding i with pairs wholly below or above it."""
    before = after = 0. if linear else -math.inf
    for i in range(size):
        outside[i] = _add(outside[i], before, linear)
        before = _add(before, ends[i], linear)
        h = size - 1 - i
        outside[h] = _add(outside[h], after, linear)
        after = _add(after, starts[h], linear)


@njit(inline="always")
def _pair_value(w, i, j, gl, a, b, linear):
    """Both read origins for the same assignment of two alleles."""
    x = _mul(w[i, j], gl[3*a+b], linear)
    if i == j:
        return x
    return _add(x, _mul(w[j, i], gl[3*b+a], linear), linear)


@njit(nogil=True)
def _components(weights, bits, gl, tree, gain, work, linear):
    """Rescore every nested reversal in O(K²), without subtraction.

    Fix the first label i. Each tree node sums second labels j in
    its subtree for all four settings of the two reversal flags.
    A descending pass adds j outside that subtree from the sibling
    and the parent's exterior. The absent state is never reversed.
    """
    linear = literally(linear)
    k = len(bits)-1
    total = _mul(weights[k, k], gl[8], linear)
    gain.fill(total)
    for i in range(k):
        a = bits[i]
        for j in range(k):
            b = bits[j]
            x = weights[i, j]
            work[j, 0] = _mul(x, gl[3*a+b], linear)
            work[j, 1] = _mul(x, gl[3*(1-a)+b], linear)
            work[j, 2] = _mul(x, gl[3*a+1-b], linear)
            work[j, 3] = _mul(x, gl[3*(1-a)+1-b], linear)
            work[j, 6] = i == j
        for r in range(k-1):
            left, right = tree[2*r], tree[2*r+1]
            for j in range(4):
                work[k+r, j] = _add(work[left, j], work[right, j], linear)
            work[k+r, 6] = work[left, 6] + work[right, 6]

        root = 2*k-2
        work[root, 4] = _pair_value(weights, i, k, gl, a, 2, linear)
        work[root, 5] = _pair_value(weights, i, k, gl, 1-a, 2, linear)
        total = _add(total, _add(work[root, 0], work[root, 4], linear), linear)
        for r in range(k-2, -1, -1):
            p = k+r
            flip = int(work[p, 6])
            value = _add(work[p, 2+flip], work[p, 4+flip], linear)
            gain[r] = _add(gain[r], value, linear)
            left, right = tree[2*r], tree[2*r+1]
            for j in range(2):
                work[left, 4+j] = _add(work[p, 4+j], work[right, j], linear)
                work[right, 4+j] = _add(work[p, 4+j], work[left, j], linear)
    for r in range(k-1):
        gain[r] = _log(gain[r], linear) - _log(total, linear)


@njit(nogil=True)
def _dose(by_pair, total, bg, known, absent, linear):
    """Resolve named pairs, one absent allele and two joint absent alleles."""
    for d in range(3):
        known[d] = _prob(by_pair[d], total, linear)
        absent[d] = _prob(by_pair[6], total, linear) * bg[d]
    for a in range(2):
        q = _prob(by_pair[3 + a], total, linear)
        absent[a] += (1 - bg[3]) * q
        absent[a + 1] += bg[3] * q


# The outer batch owns the cache for both numeric specializations.
@njit(nogil=True)
def _reduce_pairs(data, linear, rows_only):
    """Sum both orders before excluding either endpoint.

    Dosage predictions forget read origin. Conditional bit edits,
    orientation and deletion retain the two directed weights.
    """
    linear = literally(linear)
    pairs, pi, bits, gl, lanes, store, inspect, diagnostic, layout = data
    weights, partners, outside, ends, starts, sums = store
    rows_only = literally(rows_only)
    if linear:
        # The final partial vector is padded in the normalized sweep.
        lanes = _LANES
    zero = 0. if linear else -math.inf
    k = len(bits)-1
    weights.fill(zero)
    sums.fill(zero)
    partners.fill(zero)
    starts.fill(zero)
    ends.fill(zero)
    outside.fill(zero)
    # Traverse observation modes grouped by their named row. Keep
    # the original emissions for the two labels. Only a focal edit or
    # loss acts on the entire group. Starts remains per mode until
    # its contribution to each intervening group's exterior is known.
    for r in range(k+1):
        i, first = layout[r, 0], layout[r, 1]
        a = bits[i]
        for u2 in range(k, r-1, -1):
            j, second = layout[u2, 0], layout[u2, 1]
            boundary = u2 == k or layout[u2+1, 1] != second
            c = bits[j]
            tag = 6 if i == k else 3+a if j == k else a+c
            u = int(i == k) + int(j == k)
            # A polarity reversal moves agreeing modes together.
            # Preserve disputed partner alleles in all other comparisons.
            ii = first if a == bits[first] else i
            jj = second if c == bits[second] else j
            prior = _mul(pi[i], pi[j], linear)
            for b in range(lanes):
                x = _mul(prior, pairs[i, j, b], linear)
                y = x if i == j else _mul(prior, pairs[j, i, b], linear)
                if not rows_only and weights.size:
                    weights[b, ii, jj] = _add(weights[b, ii, jj], x, linear)
                    if i != j:
                        weights[b, jj, ii] = _add(weights[b, jj, ii], y, linear)
                if not rows_only and diagnostic:
                    combined = x if i == j else _add(x, y, linear)
                    sums[1, b] = _add(sums[1, b], combined, linear)
                if not rows_only and not inspect:
                    continue
                m = _mul(x, gl[3*a+c, b], linear)
                if i != j:
                    m = _add(m, _mul(y, gl[3*c+a, b], linear), linear)
                if first == second:
                    group = x if i == j else _add(x, y, linear)
                    partners[first, 6, b] = _add(partners[first, 6, b], group, linear)
                    partners[first, 8, b] = _add(partners[first, 8, b], m, linear)
                else:
                    partners[first, c, b] = _add(partners[first, c, b], x, linear)
                    partners[first, c+3, b] = _add(partners[first, c+3, b], y, linear)
                    partners[second, a, b] = _add(partners[second, a, b], y, linear)
                    partners[second, a+3, b] = _add(partners[second, a+3, b], x, linear)
                    partners[first, 7, b] = _add(partners[first, 7, b], m, linear)
                    partners[second, 7, b] = _add(partners[second, 7, b], m, linear)
                    if boundary:
                        outside[second, b] = _add(outside[second, b], starts[i, b], linear)
                starts[i, b] = _add(starts[i, b], m, linear)
                ends[second, b] = _add(ends[second, b], m, linear)
                sums[0, b] = _add(sums[0, b], m, linear)
                if not rows_only and diagnostic:
                    sums[2+tag, b] = _add(sums[2+tag, b], combined, linear)
                    sums[9+u, b] = _add(sums[9+u, b], m, linear)
    for r in range(k):
        i, first = layout[r, 0], layout[r, 1]
        if i != first:
            for b in range(lanes):
                starts[first, b] = _add(starts[first, b], starts[i, b], linear)
                starts[i, b] = zero


@njit(nogil=True)
def _moments(gl, store, lanes, linear):
    """Finish the conditional allele and deletion totals for a library vector."""
    linear = literally(linear)
    if linear:
        lanes = _LANES
    _, partners, outside, ends, starts, _ = store
    k = len(ends)-1
    for b in range(lanes):
        _outside(ends[:, b], starts[:, b], outside[:, b], k+1, linear)

    # All three possible observations use these same partner masses.
    # Their sums replace the three partner channels just consumed.
    for i in range(k):
        for b in range(lanes):
            ref = _mul(partners[i, 6, b], gl[0, b], linear)
            alt = _mul(partners[i, 6, b], gl[4, b], linear)
            deleted = outside[i, b]
            for tag in range(3):
                x, y = partners[i, tag, b], partners[i, 3+tag, b]
                ref = _add(ref, _add(_mul(x, gl[tag, b], linear), _mul(y, gl[3*tag, b], linear), linear), linear)
                alt = _add(alt, _add(_mul(x, gl[3+tag, b], linear), _mul(y, gl[3*tag+1, b], linear), linear), linear)
                doubled = gl[10 if tag == 2 else 4*tag, b]
                deleted = _add(deleted, _mul(_add(x, y, linear), doubled, linear), linear)
            partners[i, 0, b] = _add(outside[i, b], ref, linear)
            partners[i, 1, b] = _add(outside[i, b], alt, linear)
            partners[i, 2, b] = deleted


@njit(nogil=True)
def _details(bits, gl, seen, bg, output, n, t, partners, outside, ends, starts, sums, weight, linear):
    """Integrate the held-out dosage and compare both settings of every bit."""
    linear = literally(linear)
    counts, carriers, missing, odds, known, absent, loss, _, _, _, _, retained, totals, exposure = output
    k = len(bits)-1
    total, cavity = sums[0], sums[1]
    by_pair, by_missing = sums[2:9], sums[9:12]
    if missing.size:
        if known.size:
            _dose(by_pair, cavity, bg, known[n, t], absent[n, t], linear)
        for d in range(3):
            missing[n, t, d] = _prob(by_missing[d], total, linear)
    # The last column covers every pair with an unassigned copy.
    # Its diagonal is the last row and must count a second time.
    if counts.size:
        counts[n, t, -1] = min(2., _prob(_add(starts[k], ends[k], linear), total, linear))
    elif not seen and not retained.size:
        return

    # Every bit and deletion contrast shares the same intact panel.
    current = _log(total, linear)
    if loss.size and counts.size:
        # Suppress one uniformly chosen homologue in this library.
        # Each surviving allele emits a homozygote, including the
        # marginal of an unassigned partner. The denominator retains
        # both ordered read histories and the original likelihood.
        half = .5 if linear else -_LOG_TWO
        survivor = _mul(by_pair[6], gl[10], linear)
        for bit in range(2):
            single = gl[4*bit]
            survivor = _add(survivor, _mul(by_pair[2*bit], single, linear), linear)
            partner = _mul(_add(single, gl[10], linear), half, linear)
            survivor = _add(survivor, _mul(by_pair[3+bit], partner, linear), linear)
        mixed = _mul(_add(gl[0], gl[4], linear), half, linear)
        survivor = _add(survivor, _mul(by_pair[1], mixed, linear), linear)
        loss[n, t, k] = _log(survivor, linear) - current if seen else 0.
    for i in range(k):
        # One shared bit controls a repeated label. Deleting both
        # copies gives zero support to an observed cell.
        if loss.size or totals.size:
            deleted = partners[i, 2]
            gain = _log(deleted, linear) - current if seen else 0.
            if retained.size:
                # Predict dosage exposure under the intact fit. Conditioning
                # the copy count on successful erasure again would turn a
                # positive read into evidence for the depth of a deletion.
                # Outside has two survivors, cross-group pairs one, same-
                # group pairs none. Sum positive masses even at measured zero.
                half = .5 if linear else -_LOG_TWO
                alive = _add(outside[i], _mul(half, partners[i, 7], linear), linear)
                retained[i, n, t] = min(1., _prob(alive, total, linear))
            if loss.size:
                loss[n, t, i] = gain
            if totals.size:
                # A single fragment can support the same deletion at
                # several sites. Depth dispersion applies only to yield.
                term = weight*gain
                if exposure.size:
                    term *= exposure[n, t, 0]
                    retained[k+i, n, t] = term
                totals[n//_LANES, t, i] += term
            if not counts.size and not seen:
                continue
        # Both read orders and both settings include the common
        # exterior mass, even when aliased forms disagree.
        a = _log(partners[i, 1], linear)
        r = _log(partners[i, 0], linear)
        delta = a-r if seen and (math.isfinite(a) or math.isfinite(r)) else 0.
        if not counts.size:
            # Profile only. The row and site are fixed while library
            # slices accumulate the single-bit evidence independently.
            totals[n//_LANES, t, k+i] += weight*delta
            continue
        carrier = _add(partners[i, 7], partners[i, 8], linear)
        probability = min(1., _prob(carrier, total, linear))
        odds[n, t, i] = delta
        if carriers.size:
            same = partners[i, 8]
            counts[n, t, i] = min(2., _prob(_add(carrier, same, linear), total, linear))
            carriers[n, t, i] = probability
        else:
            # Only one sample vector writes to this slab. Keep row
            # support at the time of the marginal, before rounding it.
            row = totals[n//_LANES, t]
            row[k+i] += weight*delta
            row[4*k+i] = max(row[4*k+i], weight*abs(delta))
            if (abs(delta) > VOTE_TOLERANCE and probability > VOTE_TOLERANCE
                    and (delta > 0.) == bits[i]):
                row[2*k+i] += weight*int(probability > .5 + VOTE_TOLERANCE)
                row[3*k+i] += weight*probability


@njit(inline="always")
def _mix(a, b, p, linear):
    if linear:
        return (1. - p) * a + p * b
    return np.logaddexp(math.log1p(-p) + a, math.log(p) + b)


# Both readout kernels use these coordinates from local_copy.bit_weights.
LOG = 6
CHANNELS = 2 * LOG


@njit(inline="always")
def _weighted(a, b, ref, alt, linear):
    # Keep both masses. After marginalizing orientation, 1-alt can round
    # to zero even when ref carries a consequential deep-read contrast.
    if linear:
        return ref * a + alt * b
    return np.logaddexp(math.log(ref) + a, math.log(alt) + b)


@njit(nogil=True)
def _predict(weights, cavity, probability, group, bg, known, absent, linear):
    """Pilot dosages use a single bit for self-pairs and one sign per group."""
    k = len(group)-1
    law = probability.reshape((k, CHANNELS))
    soft = np.zeros(7)
    for i in range(k+1):
        for j in range(i, k+1):
            joint = weights[i, j] if i == j else _add(weights[i, j], weights[j, i], linear)
            w = _prob(joint, cavity, linear)
            if i == k:
                soft[6] += w
            elif i == j or j == k:
                a, b = (0, 2) if i == j else (3, 4)
                soft[a] += w * law[i, 2]
                soft[b] += w * law[i, 3]
            else:
                r, a = law[i, 2], law[i, 3]
                s, b = law[j, 2], law[j, 3]
                keep, flip = 1., 0.
                if group[i] == group[j]:
                    keep, flip = law[i, 1], law[i, 4]
                    r, a = law[i, 5], law[i, 0]
                    s, b = law[j, 5], law[j, 0]
                soft[0] += w * (keep*r*s + flip*a*b)
                soft[1] += w * (a*s + r*b)
                soft[2] += w * (keep*a*b + flip*r*s)
    _dose(soft, 1., bg, known, absent, True)


@njit(nogil=True)
def _exclusive(matrix, group, within, result, scratch, linear):
    """Sum all unordered pairs in a group that omit each successive row.

    The outer matrix treats every sign group as one endpoint. Its inner
    matrices instead separate the rows of each sign group. Keep only
    positive sums so that excluding a near-certain pair retains its tail.
    """
    n = len(group) - int(within)
    starts, ends, before, after = scratch
    zero = 0. if linear else -math.inf
    before.fill(zero)
    after.fill(zero)
    result.fill(zero)
    for i in range(n):
        ends[i] = matrix[i, i]
    for i in range(n):
        suffix = zero
        for j in range(n-1, i, -1):
            if within and group[i] != group[j]:
                continue
            # At j, suffix covers the terms with first < j < second.
            result[j] = _add(result[j], suffix, linear)
            value = matrix[i, j]
            suffix = _add(suffix, value, linear)
            ends[j] = _add(ends[j], value, linear)
        starts[i] = _add(suffix, matrix[i, i], linear)
    for i in range(n):
        a = group[i] if within else 0
        result[i] = _add(result[i], before[a], linear)
        before[a] = _add(before[a], ends[i], linear)
        j = n-1-i
        b = group[j] if within else 0
        result[j] = _add(result[j], after[b], linear)
        after[b] = _add(after[b], starts[j], linear)


@njit(nogil=True)
def _row_scores(weights, cavity, gl, prob, group, matrices, work, result, precision, linear):
    """One conditional likelihood for each focal row, sign and final bit.

    Split the support into pairs outside its group, pairs touching its
    group but omitting the row, and pairs carrying the row. One pass over
    ordered partners plus three quadratic reductions gives every row.
    The final product across validation carriers shares both the focal
    bit and its sign. Other bits are integrated within each cell.
    """
    linear = literally(linear)
    k = len(group)-1
    law = prob.reshape((k, CHANNELS))
    offset = 0 if linear else LOG
    zero = 0. if linear else -math.inf
    matrices.fill(zero)
    incident = work[:4]
    incident.fill(zero)
    # The last endpoint denotes an absent row. A pair of absent copies
    # uses the original joint background and lies outside every group.
    matrices[0, k, k] = _mul(weights[k, k], gl[8], linear)
    for i in range(k):
        a = group[i]
        for j in range(k+1):
            b = group[j]
            total = zero
            if i == j:
                r0 = _mul(weights[i, i], gl[0], linear)
                a0 = _mul(weights[i, i], gl[4], linear)
            elif j == k:
                r0 = _pair_value(weights, i, j, gl, 0, 2, linear)
                a0 = _pair_value(weights, i, j, gl, 1, 2, linear)
            else:
                r0 = _pair_value(weights, i, j, gl, 0, 0, linear)
                r1 = _pair_value(weights, i, j, gl, 0, 1, linear)
                a0 = _pair_value(weights, i, j, gl, 1, 0, linear)
                a1 = _pair_value(weights, i, j, gl, 1, 1, linear)
            for sign in range(2):
                if i == j or j == k:
                    x, y = r0, a0
                else:
                    if a == b:
                        r, s = law[j, offset+5], law[j, offset]
                        if sign:
                            r, s = s, r
                    else:
                        r, s = law[j, offset+2], law[j, offset+3]
                    x = _mix_orders(r, s, r0, r1, linear)
                    y = _mix_orders(r, s, a0, a1, linear)
                incident[2*sign, i] = _add(incident[2*sign, i], x, linear)
                incident[2*sign+1, i] = _add(incident[2*sign+1, i], y, linear)
                # Within a group store an unordered edge once. A partner
                # outside the group touches just i on this inner axis.
                if a != b or i <= j:
                    r, s = law[i, offset+5], law[i, offset]
                    value = _mix_orders(r, s, y, x, linear) if sign else _mix_orders(r, s, x, y, linear)
                    end = j if a == b else i
                    layer = matrices[1+sign]
                    layer[i, end] = _add(layer[i, end], value, linear)
                    if i <= j:
                        if sign:
                            total = _mix_orders(law[i, offset+1], law[i, offset+4], total, value, linear)
                        else:
                            total = value
            if i <= j:
                first, last = min(a, b), max(a, b)
                matrices[0, first, last] = _add(matrices[0, first, last], total, linear)

    outside = work[4:7]
    for level in range(3):
        _exclusive(matrices[level], group, level != 0, outside[level], work[7:], linear)
    normal = _log(cavity, linear)
    for i in range(k):
        for sign in range(2):
            other = _add(outside[0, group[i]], outside[sign+1, i], linear)
            for bit in range(2):
                slot = 2*sign+bit
                value = _add(other, incident[slot, i], linear)
                result[4*i+slot] += precision*(_log(value, linear) - normal)


@njit(nogil=True)
def _emit_details(packet, linear):
    linear = literally(linear)
    (pairs, pi, bits, emission, table, bg, output, first, lanes, t, store,
     probability, groups, work, matrices, row_work, aliases, precision) = packet
    inspect = output[0].size != 0 or output[12].size != 0
    diagnostic = output[2].size != 0 or probability.size != 0
    data = pairs, pi, bits, emission, lanes, store, inspect, diagnostic, aliases
    weights, partners, outside, ends, starts, sums = store
    # Let the compiler omit unused matrix and dosage writes when
    # fitting rows. Both requests use the same ordered accumulation.
    if inspect and not weights.size and not diagnostic:
        _reduce_pairs(data, linear, True)
    else:
        _reduce_pairs(data, linear, False)
    if inspect:
        _moments(emission, store, lanes, linear)
    for b in range(lanes):
        n = first+b
        gl = emission[:, b]
        if output[9].size:
            _components(weights[b], bits, gl, groups[t], output[9][n, t], work, linear)
        if inspect:
            _details(bits, gl, table[n, t, 8] > 0., bg[n, t], output, n, t,
                     partners[:, :, b], outside[:, b], ends[:, b], starts[:, b], sums[:, b], precision[n], linear)
        cavity = sums[1, b]
        if output[7].size:
            _predict(weights[b], cavity, probability[t], groups[t], bg[n, t],
                     output[7][n, t], output[8][n, t], linear)
        if output[10].size and table[n, t, 8]:
            _row_scores(weights[b], cavity, gl, probability[t], groups[t], matrices, row_work,
                        output[10][n//_LANES, t], precision[n], linear)


# The batch caller owns the compiled cache for all literal combinations.
@njit(nogil=True)
def _pass(data, forward, linear, record, context):
    """Choose the exact pair layout once per sample vector."""
    forward = literally(forward)
    linear = literally(linear)
    record = literally(record)
    if data[-1]:
        _sweep(data, forward, linear, record, True, context)
    else:
        _sweep(data, forward, linear, record, False, context)


@njit(nogil=True, fastmath={"contract"})
def _sweep(data, forward, linear, record, ordered, context):
    """One sweep of two independently redrawing copies with a carried order.

    D is the previous emitted density relative to π⊗π. Mix D with Dᵀ
    using swap probability (1−ρ)/2, giving B with weighted row and
    column means u,v and overall mean z. At retention a, redraw r and
    previous forward normalizer c, the incoming density is

        (a² B_ij + ar (u_i + v_j) + r² z) / c.

    The transition is reversible. Running it back with the same edge
    and forward normalizers gives the likelihood of future data. The
    cavity is the product of the two incoming densities, before the
    local observation or stationary weights. Frequency updates need
    only two length-S redraw vectors per site instead of this history.
    When the emissions are symmetric, the two orderings have the
    same density. Store one triangle in place, alias both sets of
    marginal sums, and give a diagonal only one contribution to each.
    The forward history stores only visited pairs. On reversal the
    current site's cavity is consumed immediately, before it is reused.
    Besides the reducer, allow 3 S² + 6 S + 6 doubles per lane.
    """
    forward = literally(forward)
    linear = literally(linear)
    record = literally(record)
    ordered = literally(ordered)
    rows, gl, edges, pi, history, result, reset, inverse, evidence, prefix, reuse, _ = data
    width = _LANES if linear else len(evidence)
    length, s = rows.shape
    tally = reset.size > 0
    zero = 0. if linear else -math.inf
    unit = 1. if linear else 0.
    half = .5 if linear else -math.log(2.)
    second_slot = int(ordered)
    sides = 1 + second_slot
    state = np.full((sides, s, s, _LANES), zero)
    marginal = np.full((sides, s, _LANES), zero)
    shifts = np.empty_like(marginal)
    draws = np.full_like(marginal, zero)
    first, second = marginal[0], marginal[second_slot]
    left, right = shifts[0], shifts[second_slot]
    draw1, draw2 = draws[0], draws[second_slot]
    total = np.full(_LANES, unit)
    stay = np.empty(_LANES)
    swap = np.empty(_LANES)
    one = np.empty(_LANES)
    other = np.empty(_LANES)
    both = np.empty(_LANES)
    cavity = np.empty((s if record and not forward else 0, s, _LANES))
    # No stationary weights enter the prefix of a single plateau.
    # Its normalizers are all one. Re-enter at the last observation
    # to use the very same marginal sums and terminal draw counts.
    begin = 0
    if forward and not record and reuse:
        begin = length-1
        inverse[begin-1, :width] = unit
    # Sites depend on the preceding density. Samples are independent.
    for step in range(begin, length):
        t = step if forward else length - 1 - step
        old = state[second_slot * (step % 2)]
        new = state[second_slot * (1 - step % 2)]
        if forward and not record and prefix.size and step == length-1:
            if reuse:
                old = prefix
            else:
                prefix[:] = old
        # The open boundary replaces both copies, even for one site.
        a, r = zero, unit
        incoming = previous = t
        if step:
            incoming = t if forward else t + 1
            previous = t - 1 if forward else t + 1
            a = edges[incoming - 1, 0 if linear else 2]
            r = edges[incoming - 1, 1 if linear else 3]
        # Zero map intervals have a structural -inf log redraw. Never
        # infer absence from an underflowed positive transition.
        # A vector of multiplications by zero costs less than a branch
        # in the inner density loop. Avoid the log reductions across a
        # plateau, where each addition is a transcendental operation.
        redraw = linear or not step or edges[incoming-1, 3] > -math.inf
        aa = _mul(a, a, linear)
        ar = _mul(a, r, linear)
        rr = _mul(_mul(r, r, linear), half, linear)
        for b in range(width):
            scale = inverse[previous, b] if step else unit
            h = .5 * (1. - gl[incoming, 9, b]) if ordered and step else 0.
            keep = 1. - h if linear else math.log1p(-h)
            flip = h if linear else np.log(h)
            stay[b] = _mul(_mul(aa, scale, linear), keep, linear)
            swap[b] = _mul(_mul(aa, scale, linear), flip, linear)
            if redraw:
                one[b] = _mul(_mul(ar, scale, linear), keep, linear)
                other[b] = _mul(_mul(ar, scale, linear), flip, linear)
                both[b] = _mul(rr, _mul(total[b], scale, linear), linear)
        # An incoming redraw consumes and clears the preceding reduction.
        # When it is absent the marginal arrays are already zero.
        for i in range(s if redraw else 0):
            p = pi[i]
            for b in range(width):
                x, y = first[i, b], second[i, b]
                u = _add(_mix_orders(one[b], other[b], x, y, linear), both[b], linear)
                left[i, b] = u
                first[i, b] = zero
                if ordered:
                    v = _add(_mix_orders(one[b], other[b], y, x, linear), both[b], linear)
                    right[i, b] = v
                    second[i, b] = zero
                if tally and forward:
                    # A double redraw contributes once to each slot.
                    reset[t, 0, i, b] = _mul(p, _add(u, both[b], linear), linear)
                    if ordered:
                        reset[t, 1, i, b] = _mul(p, _add(v, both[b], linear), linear)
        # Across an exact zero-redraw edge the state carries through,
        # possibly reversing order, but no marginal enters the next step.
        # Keep every site cavity. Normalize the whole run at its endpoint.
        edge = t if forward else t-1
        reduce = edge < 0 or edge == len(edges) or edges[edge, 3] > -math.inf
        if reduce:
            total.fill(zero)
        slot = 0
        for i in range(s):
            pi_i = pi[i]
            tag = 3 * rows[t, i]
            for j in range(0 if ordered else i, s):
                partner = ordered or i != j
                pi_j = pi[j]
                pair = tag + rows[t, j]
                for b in range(width):
                    x = (_mix_orders(stay[b], swap[b], old[i, j, b], old[j, i, b], linear)
                         if ordered else _mul(stay[b], old[i, j, b], linear))
                    prior = _add(x, _add(left[i, b], right[j, b], linear), linear) if redraw else x
                    if record:
                        if forward:
                            history[t, slot, b] = prior
                        else:
                            value = _mul(history[t, slot, b], prior, linear)
                            cavity[i, j, b] = value
                            if not ordered:
                                cavity[j, i, b] = value
                    y = _mul(prior, gl[t, pair, b], linear)
                    new[i, j, b] = y
                slot += 1
                if not reduce:
                    continue
                for b in range(width):
                    y = new[i, j, b]
                    first[i, b] = _add(first[i, b], _mul(pi_j, y, linear), linear)
                    if partner:
                        second[j, b] = _add(second[j, b], _mul(pi_i, y, linear), linear)
                    if not forward and tally:
                        # Redrawing i leaves the second slot j, and vice versa.
                        draw1[i, b] = _add(draw1[i, b], _mul(reset[t, second_slot, j, b], y, linear), linear)
                        if partner:
                            draw2[j, b] = _add(draw2[j, b], _mul(reset[t, 0, i, b], y, linear), linear)
            if reduce:
                for b in range(width):
                    total[b] = _add(total[b], _mul(pi_i, first[i, b], linear), linear)
        if not reduce:
            if forward:
                inverse[t, :width] = unit
        elif forward:
            for b in range(width):
                if (total[b] <= 0.) if linear else (not math.isfinite(total[b])):
                    raise ValueError("impossible evidence on the supplied panel")
                inverse[t, b] = 1. / total[b] if linear else -total[b]
                evidence[b] += _log(total[b], linear)
        elif tally:
            for i in range(s):
                p = pi[i]
                for b in range(width):
                    count = _add(draw1[i, b], draw2[i, b], linear)
                    draw1[i, b] = draw2[i, b] = zero
                    d = _mul(_mul(p, inverse[t, b], linear), count, linear)
                    result[i, b] += d if linear else math.exp(d)

        if context is not None:
            (table, bg, output, start, lanes, packed, probability, groups,
             work, matrices, row_work, aliases, precision) = context
            packet = (cavity, pi, rows[t], gl[t], table, bg, output, start, lanes,
                      t, packed, probability, groups, work, matrices, row_work, aliases, precision)
            _emit_details(packet, linear)

    if forward and not record and not tally:
        # A proposal needs only its terminal occupancy. The normalizer
        # already includes both labels and all preceding observations.
        for i in range(s):
            for b in range(width):
                value = _add(first[i, b], second[i, b], linear)
                result[i, b] = _prob(_mul(pi[i], value, linear), total[b], linear)


# Keep the compiled entry and its sample layout in the same module.
# A direct Numba caller invalidates disk cache entries by source file.
@njit(cache=True, nogil=True)
def _copy_batch(rows, prepared, prior, first, stop, scores, draws, output,
                probability, groups, endpoint, memo, aliases):
    """One sample vector using one ordered recurrence in either numeric range."""
    table, bg, edges, single, (base, precision), ordered, active, room = prepared
    g = first // _LANES
    length, s = rows.shape
    details = output[0].size > 0 or output[12].size > 0 or output[9].size > 0 or probability.size > 0
    pairs = s*s if ordered[g] else s*(s+1)//2
    history = np.empty((length if details else 0, pairs, _LANES))
    roles = 1 + int(ordered[g])
    reset = np.empty((length if draws.size and not endpoint else 0, roles, s, _LANES))
    inverse = np.empty((length, _LANES))
    result = np.zeros((s, _LANES))
    log_prior = np.log(prior)
    headroom = room[g] + 8.*np.min(log_prior)
    if output[6].size:
        # Erasing either homologue in the whole library leaves one
        # survivor. Unlike an intact absent pair it cannot emit a
        # heterozygote. Include its homozygote mixture in the bound.
        headroom += np.min(table[first:stop, :, 5])
    linear = headroom > 0.
    evidence = np.zeros(_LANES if linear else stop-first)
    pi = prior if linear else log_prior
    prefix = table[:0]
    reuse = False
    cache, coordinate = memo
    if endpoint and coordinate.size:
        # An update can change the numerical range. Invalidate a prefix
        # in the other coordinate system, including at zero prior mass.
        kind = 1 if linear else -1
        reuse = coordinate[g] == kind
        prefix = cache[g]
        coordinate[g] = kind
    if linear:
        gl = single[g]
    else:
        gl = np.empty((length, 11, _LANES))
        for t in range(length-1 if reuse else 0, length):
            for b in range(stop-first):
                for d in range(11):
                    gl[t, d, b] = table[first+b, t, 12+d]
    for b in range(stop-first):
        evidence[b] = base[first+b]
    data = rows, gl, edges, pi, history, result, reset, inverse, evidence, prefix, reuse, ordered[g]
    if details:
        weights = np.empty((_LANES, s if groups.size else 0, s))
        partners = np.empty((s, 9, _LANES))
        scans = np.empty((3, s, _LANES))
        sums = np.empty((12, _LANES))
        packed = weights, partners, scans[0], scans[1], scans[2], sums
        work = np.empty((2*s-3 if output[9].size else 0, 7))
        width = s if output[10].size else 0
        matrices = np.empty((3, width, width))
        row_work = np.empty((11, width))
        context = (table, bg, output, first, stop-first, packed, probability, groups,
                   work, matrices, row_work, aliases, precision)
        if linear:
            _pass(data, True, True, True, None)
            _pass(data, False, True, True, context)
        else:
            _pass(data, True, False, True, None)
            _pass(data, False, False, True, context)
    elif linear:
        _pass(data, True, True, False, None)
        if not endpoint:
            _pass(data, False, True, False, None)
    else:
        _pass(data, True, False, False, None)
        if not endpoint:
            _pass(data, False, False, False, None)
    for b in range(stop-first):
        n = first+b
        scores[n] = evidence[b]
        if draws.size:
            for i in range(s-1):
                draws[n, i] = precision[n]*result[i, b] if active[n] else 0.
