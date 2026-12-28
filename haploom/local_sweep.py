"""Ordered local copying in stationary-density coordinates."""

import math

import numpy as np
from numba import literally, njit


# Independent samples share one panel and map. Contiguous vectors let
# LLVM pack the two sweeps within each budgeted sample batch.
_LANES = 64


@njit(inline="always")
def _add(a, b, linear):
    return a + b if linear else np.logaddexp(a, b)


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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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
def _reduce_pairs(data, linear):
    """Sum both orders before excluding either endpoint.

    Dosage predictions forget read origin. Conditional bit edits,
    orientation and deletion retain the two directed weights.
    """
    linear = literally(linear)
    pairs, pi, bits, gl, lanes, store, inspect, diagnostic = data
    weights, partners, outside, ends, starts, sums = store
    zero = 0. if linear else -math.inf
    k = len(bits)-1
    sums.fill(zero)
    partners.fill(zero)
    starts.fill(zero)
    ends.fill(zero)
    outside.fill(zero)
    for i in range(k+1):
        a = bits[i]
        for j in range(k, i-1, -1):
            c = bits[j]
            tag = 6 if i == k else 3+a if j == k else a+c
            u = int(i == k) + int(j == k)
            prior = _mul(pi[i], pi[j], linear)
            for b in range(lanes):
                x = _mul(prior, pairs[i, j, b], linear)
                y = x if i == j else _mul(prior, pairs[j, i, b], linear)
                if weights.size:
                    weights[b, i, j], weights[b, j, i] = x, y
                if not inspect:
                    continue
                m = _mul(x, gl[3*a+c, b], linear)
                if i == j:
                    partners[i, 6, b] = x
                else:
                    m = _add(m, _mul(y, gl[3*c+a, b], linear), linear)
                    partners[i, c, b] = _add(partners[i, c, b], x, linear)
                    partners[i, c+3, b] = _add(partners[i, c+3, b], y, linear)
                    partners[j, a, b] = _add(partners[j, a, b], y, linear)
                    partners[j, a+3, b] = _add(partners[j, a+3, b], x, linear)
                    x = _add(x, y, linear)
                    # Row i's strict suffix has i < j < second label.
                    outside[j, b] = _add(outside[j, b], starts[i, b], linear)
                starts[i, b] = _add(starts[i, b], m, linear)
                ends[j, b] = _add(ends[j, b], m, linear)
                sums[0, b] = _add(sums[0, b], m, linear)
                if diagnostic:
                    sums[1, b] = _add(sums[1, b], x, linear)
                    sums[2+tag, b] = _add(sums[2+tag, b], x, linear)
                    sums[9+u, b] = _add(sums[9+u, b], m, linear)


@njit(nogil=True)
def _details(bits, gl, seen, bg, output, n, t, partners, outside, ends, starts, sums, linear):
    """Integrate the held-out dosage and compare both settings of every bit."""
    linear = literally(linear)
    counts, carriers, missing, odds, known, absent, loss, _, _, _, _ = output
    k = len(bits)-1
    total, cavity = sums[0], sums[1]
    by_pair, by_missing = sums[2:9], sums[9:12]
    if missing.size:
        _dose(by_pair, cavity, bg, known[n, t], absent[n, t], linear)
        for d in range(3):
            missing[n, t, d] = _prob(by_missing[d], total, linear)
    # The last column covers every pair with an unassigned copy.
    # Its diagonal is the last row and must count a second time.
    counts[n, t, k] = min(2., _prob(_add(starts[k], ends[k], linear), total, linear))

    _outside(ends, starts, outside, k+1, linear)
    # Every bit and deletion contrast shares the same intact panel.
    current = _log(total, linear)
    for i in range(k):
        # One shared bit controls a repeated label. Deleting both
        # copies gives zero support to an observed cell.
        ref = _mul(partners[i, 6], gl[0], linear)
        alt = _mul(partners[i, 6], gl[4], linear)
        deleted = outside[i]
        for tag in range(3):
            x, y = partners[i, tag], partners[i, 3+tag]
            ref = _add(ref, _add(_mul(x, gl[tag], linear), _mul(y, gl[3*tag], linear), linear), linear)
            alt = _add(alt, _add(_mul(x, gl[3+tag], linear), _mul(y, gl[3*tag+1], linear), linear), linear)
            if loss.size:
                doubled = gl[10 if tag == 2 else 4*tag]
                deleted = _add(deleted, _mul(_add(x, y, linear), doubled, linear), linear)
        carrier, opposite = (ref, alt) if bits[i] == 0 else (alt, ref)
        same = _mul(partners[i, 6], gl[4*bits[i]], linear)
        counts[n, t, i] = min(2., _prob(_add(carrier, same, linear), total, linear))
        carriers[n, t, i] = min(1., _prob(carrier, total, linear))
        revised = _add(outside[i], opposite, linear)
        odds[n, t, i] = (1 - 2*bits[i])*(_log(revised, linear) - current) if seen else 0.
        if loss.size:
            loss[n, t, i] = _log(deleted, linear) - current if seen else 0.
    return cavity


@njit(inline="always")
def _mix(a, b, p, linear):
    if linear:
        return (1. - p) * a + p * b
    return np.logaddexp(math.log1p(-p) + a, math.log(p) + b)


@njit(inline="always")
def _weighted(a, b, ref, alt, linear):
    # Keep both masses. After marginalizing orientation, 1-alt can round
    # to zero even when ref carries a consequential deep-read contrast.
    if linear:
        return ref * a + alt * b
    return np.logaddexp(math.log(ref) + a, math.log(alt) + b)


@njit(cache=True, nogil=True)
def _predict(weights, cavity, probability, group, bg, known, absent, linear):
    """Pilot dosages use a single bit for self-pairs and one sign per group."""
    k = len(group)-1
    soft = np.zeros(7)
    for i in range(k+1):
        for j in range(i, k+1):
            joint = weights[i, j] if i == j else _add(weights[i, j], weights[j, i], linear)
            w = _prob(joint, cavity, linear)
            if i == k:
                soft[6] += w
            elif i == j or j == k:
                a, b = (0, 2) if i == j else (3, 4)
                soft[a] += w * probability[2*k+i]
                soft[b] += w * probability[3*k+i]
            else:
                r, a = probability[2*k+i], probability[3*k+i]
                s, b = probability[2*k+j], probability[3*k+j]
                keep, flip = 1., 0.
                if group[i] == group[j]:
                    keep, flip = probability[k+i], probability[4*k+i]
                    a, b = probability[i], probability[j]
                    r, s = 1.-a, 1.-b
                soft[0] += w * (keep*r*s + flip*a*b)
                soft[1] += w * (a*s + r*b)
                soft[2] += w * (keep*a*b + flip*r*s)
    _dose(soft, 1., bg, known, absent, True)


@njit(cache=True, nogil=True)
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
def _row_scores(weights, cavity, gl, prob, group, matrices, work, result, linear):
    """One conditional likelihood for each focal row, sign and final bit.

    Split the support into pairs outside its group, pairs touching its
    group but omitting the row, and pairs carrying the row. One pass over
    ordered partners plus three quadratic reductions gives every row.
    The final product across validation carriers shares both the focal
    bit and its sign. Other bits are integrated within each cell.
    """
    linear = literally(linear)
    k = len(group)-1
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
                elif a == b:
                    # Keep small probabilities of the opposite orientation.
                    x = _mix(r1, r0, prob[j], linear) if sign else _mix(r0, r1, prob[j], linear)
                    y = _mix(a1, a0, prob[j], linear) if sign else _mix(a0, a1, prob[j], linear)
                else:
                    r, s = prob[2*k+j], prob[3*k+j]
                    x = _weighted(r0, r1, r, s, linear)
                    y = _weighted(a0, a1, r, s, linear)
                incident[2*sign, i] = _add(incident[2*sign, i], x, linear)
                incident[2*sign+1, i] = _add(incident[2*sign+1, i], y, linear)
                # Within a group store an unordered edge once. A partner
                # outside the group touches just i on this inner axis.
                if a != b or i <= j:
                    value = _mix(y, x, prob[i], linear) if sign else _mix(x, y, prob[i], linear)
                    end = j if a == b else i
                    layer = matrices[1+sign]
                    layer[i, end] = _add(layer[i, end], value, linear)
                    if i <= j:
                        if sign:
                            total = _mix(value, total, prob[k+i], linear)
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
                result[4*i+slot] += _log(value, linear) - normal


@njit(nogil=True)
def _emit_details(packet, linear):
    linear = literally(linear)
    (pairs, pi, bits, emission, table, bg, output, first, lanes, t, store,
     probability, groups, work, matrices, row_work) = packet
    inspect = output[0].size != 0
    data = pairs, pi, bits, emission, lanes, store, inspect, output[2].size != 0
    _reduce_pairs(data, linear)
    weights, partners, outside, ends, starts, sums = store
    for b in range(lanes):
        n = first+b
        gl = emission[:, b]
        if output[9].size:
            _components(weights[b], bits, gl, groups[t], output[9][n, t], work, linear)
        if not inspect:
            continue
        cavity = _details(bits, gl, table[n, t, 8] > 0., bg[n, t], output, n, t,
                          partners[:, :, b], outside[:, b], ends[:, b], starts[:, b], sums[:, b], linear)
        if probability.size:
            _predict(weights[b], cavity, probability[t], groups[t], bg[n, t],
                     output[7][n, t], output[8][n, t], linear)
        if output[10].size and table[n, t, 8]:
            _row_scores(weights[b], cavity, gl, probability[t], groups[t], matrices, row_work,
                        output[10][n//_LANES, t], linear)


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
    rows, gl, edges, pi, history, result, reset, inverse, evidence, _ = data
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
    draws = np.empty_like(marginal)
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
    # Sites depend on the preceding density. Samples are independent.
    for step in range(length):
        t = step if forward else length - 1 - step
        old = state[second_slot * (step % 2)]
        new = state[second_slot * (1 - step % 2)]
        # The open boundary replaces both copies, even for one site.
        a, r = zero, unit
        incoming = previous = t
        if step:
            incoming = t if forward else t + 1
            previous = t - 1 if forward else t + 1
            a = edges[incoming - 1, 0 if linear else 2]
            r = edges[incoming - 1, 1 if linear else 3]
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
            one[b] = _mul(_mul(ar, scale, linear), keep, linear)
            other[b] = _mul(_mul(ar, scale, linear), flip, linear)
            both[b] = _mul(rr, _mul(total[b], scale, linear), linear)
        for i in range(s):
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
                if tally:
                    if forward:
                        # A double redraw contributes once to each slot.
                        reset[t, 0, i, b] = _mul(p, _add(u, both[b], linear), linear)
                        if ordered:
                            reset[t, 1, i, b] = _mul(p, _add(v, both[b], linear), linear)
                    else:
                        draw1[i, b] = draw2[i, b] = zero
        # Across an exact zero-redraw edge the state carries through,
        # possibly reversing order, but no marginal enters the next step.
        # Keep every site cavity. Normalize the whole run at its endpoint.
        edge = t if forward else t-1
        reduce = edge < 0 or edge == len(edges) or edges[edge, 3] > -math.inf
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
                    prior = _add(x, _add(left[i, b], right[j, b], linear), linear)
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
                    d = _mul(_mul(p, inverse[t, b], linear), count, linear)
                    result[i, b] += d if linear else math.exp(d)

        if context is not None:
            (table, bg, output, start, lanes, packed, probability, groups,
             work, matrices, row_work) = context
            packet = (cavity, pi, rows[t], gl[t], table, bg, output, start, lanes,
                      t, packed, probability, groups, work, matrices, row_work)
            _emit_details(packet, linear)

    if forward and not record and not tally:
        # A proposal needs only its terminal occupancy. The normalizer
        # already includes both labels and all preceding observations.
        for i in range(s):
            for b in range(width):
                value = _add(first[i, b], second[i, b], linear)
                result[i, b] = _prob(_mul(pi[i], value, linear), total[b], linear)
