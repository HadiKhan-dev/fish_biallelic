"""Shared founder alleles conditional on the two flanks of an omitted interval.

For fair, distinct founder bits x, a sample contributes

    Q(x) = sum_ab q[a,b] L(x[a]+x[b]).

The ordered ancestry probabilities q exclude the entire target. An alias
is a single bit even across individuals. One unexplained copy uses the
cohort ALT marginal, two use its dosage distribution. The product over
samples is a composite likelihood conditional on the assembled paths.
Neither previous calls nor a local panel prior contribute a second time.

Sum independent components separately. At both poles of a component,
evaluate every assignment through distance two exactly. These cover the
cube through five bits. Also reverse linked groups, individually and
jointly. Extend once around the strongest represented assignment and
count the union once. Remaining states use a uniform variational trial.
Its evidence is a lower bound, its normalized marginals are estimates
and may be overconfident when several weakly oriented groups coexist.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from .local import WITHHOLD
from .local_sweep import _components as _reversals
from .local_sweep import _add, _log, _mul, _weighted
from .local_release import _ROUNDING, _calibrated, redraw_share
from .path_sum import _LOG_TINY
from .read_dependence import _view

_LOG_TWO = math.log(2.)
_LOG_ODDS = math.log((1. - WITHHOLD) / WITHHOLD)


@dataclass(frozen=True)
class SiteRefit:
    """Conditional results on chromosome slots × target sites.

    ALT probabilities integrate the two orientations. A call of −1
    withholds the label. Support is favourable carrier mass in samples.
    Witness records sufficient observed carriers for a possible call.
    It is never an external witness for a second fit of the same data.
    """

    calls: np.ndarray
    alt_probability: np.ndarray
    support: np.ndarray
    witness: np.ndarray


@njit
def _aliases(owner):
    code = np.empty(len(owner)+1, np.int64)
    count = 0
    for i in range(len(owner)):
        for j in range(i):
            if owner[j] == owner[i]:
                code[i] = code[j]
                break
        else:
            code[i] = count
            count += 1
    code[-1] = count
    return code


@njit
def _fold(q, code, out):
    """Sum ordered slot probabilities into unordered owner pairs."""
    out.fill(0.)
    for i in range(len(code)):
        a = code[i]
        for j in range(i, len(code)):
            b = code[j]
            w = q[i, j] if i == j else q[i, j] + q[j, i]
            out[min(a, b), max(a, b)] += w
    for i in range(len(out)):
        for j in range(i):
            out[i, j] = out[j, i]


@njit(inline="always")
def _join(labels, i, j):
    """Each successful merge reduces the count. O(K²) over all merges."""
    if labels[i] != labels[j]:
        old = labels[j]
        for t in range(len(labels)):
            if labels[t] == old:
                labels[t] = labels[i]


@njit
def _relations(pair):
    """Propagate parity on a maximum spanning forest of signed contrasts.

    The strongest contradictory edge is weakest on its own cycle. Every
    contradictory cycle must lose an edge. Keep only connections stronger
    than that conflict level so tied edges cannot choose the partition.
    """
    n = len(pair)
    root = np.arange(n)
    color = np.zeros(n, np.int64)
    best = np.zeros(n)
    order = np.empty(n, np.int64)
    weight = np.empty(n)
    conflict = 0.
    for t in range(n):
        a = np.argmax(best)
        order[t] = a
        weight[a] = best[a]
        best[a] = -1.
        for b in range(n):
            d = pair[a, b]
            y = color[a] ^ int(d > 0.)
            if best[b] < 0.:
                if color[b] != y:
                    conflict = max(conflict, abs(d))
            elif abs(d) > best[b]:
                best[b] = abs(d)
                color[b] = y
                root[b] = a
    for a in order:
        root[a] = root[root[a]] if weight[a] > conflict + _ROUNDING else a
    return root, color


@njit
def _components(q, gl, bg, observed, code):
    """A site's sample factors connect names. Their signs nominate poles.

    The single-bit contrast averages a named partner over fair alleles.
    The mixed difference nominates opposing or agreeing bits. These
    scores only locate the shells. Actual weights use the full Q.

    Sharing a sample factor does not imply sharing orientation. In
    signed bits, Q is a constant plus linear and two-bit terms. A
    connected set of two-bit terms with no linear contrast in any
    sample is exactly symmetric under reversal of that entire set.
    """
    k = code[-1]
    component = np.arange(k)
    sign = np.arange(k)
    identified = np.zeros(k, np.bool_)
    sample = np.full(len(q), -1, np.int64)
    unary = np.zeros(k)
    pair = np.zeros((k+1, k+1))
    w = np.empty((k+1, k+1))
    for n in range(len(q)):
        if not observed[n] or gl[n, 0] == gl[n, 1] == gl[n, 2]:
            continue
        _fold(q[n], code, w)
        a, b, c = np.exp(gl[n] - gl[n].max())
        f = bg[n, 2] + .5*bg[n, 1]
        gap = (1.-f)*(b-a) + f*(c-b)
        for i in range(k):
            off = 0.
            for j in range(k):
                if i != j:
                    off += w[i, j]
                    pair[i, j] += w[i, j]*(2.*b-a-c)
                    if i < j and w[i, j] > 0. and 2.*b != a+c:
                        _join(sign, i, j)
            if w[i, i] + off + w[i, k] == 0.:
                continue
            delta = (w[i, i] + .5*off)*(c-a) + w[i, k]*gap
            unary[i] += delta
            # A self-pair excludes heterozygotes. Both homozygotes may
            # underflow relative to the latter although their odds differ.
            if delta != 0. or a == c == 0. and gl[n, 0] != gl[n, 2]:
                identified[i] = True
            if sample[n] < 0:
                sample[n] = i
            else:
                _join(component, sample[n], i)

    # Treat REF as the fixed endpoint of every unary contrast. In signed
    # coordinates the unary coefficient is delta/2 and the pair coefficient
    # is the mixed difference/4. Rank both on the same scale so a tiny
    # competing ancestry cannot impose its phase on two strong anchors.
    directed = np.zeros(k, np.bool_)
    for i in range(k):
        pair[i, k] = pair[k, i] = 2.*unary[i]
        directed[sign[i]] |= identified[i]
    roots, color = _relations(pair)
    field = np.zeros(k+1)
    mode = np.empty(k, np.int64)
    for i in range(k):
        field[roots[i]] += (1-2*color[i])*unary[i]
    for i in range(k):
        contrast = field[roots[i]] * (1-2*color[i])
        if roots[i] == roots[k] or not directed[sign[i]]:
            mode[i] = color[i] ^ color[k]
            continue
        # A cut can leave a group without a direction. Its raw color
        # depends on which owner was visited first. Use the local field
        # and its response to a small tilt of each partner toward ALT
        # proportional to that partner's unary contrast. A positive
        # pair coefficient favors opposite alleles, hence the minus.
        if abs(contrast) <= _ROUNDING:
            contrast = unary[i]
        if abs(contrast) <= _ROUNDING:
            for j in range(k):
                contrast -= pair[i, j]*unary[j]
        mode[i] = -1 if abs(contrast) <= _ROUNDING else int(contrast > 0.)
    return component, sample, mode, directed[sign], pair, unary


@njit
def _groups(pair, unary, mode):
    """Choose linked reversals, using the pair matrix as scratch."""
    k = len(mode)
    # Nominate groups of labels better explained by their relation
    # to one another than by a direct contrast. Keep every best tie.
    groups = np.arange(k)
    for i in range(k):
        best = 2.*abs(unary[i])
        for j in range(k):
            pair[i, j] *= 1 if mode[i] != mode[j] else -1
            best = max(best, pair[i, j])
        if best > 2.*abs(unary[i]) + _ROUNDING:
            for j in range(k):
                if pair[i, j] >= best - _ROUNDING:
                    _join(groups, i, j)
    return groups


@njit
def _phase_plan(group):
    """Build discovery's reversal tree and index extra, distinct assignments.

    Try each whole group, their union, and that union minus each group.
    Hold directly oriented singletons fixed. A reversal within distance
    two of either existing pole has already been evaluated.
    """
    k = len(group)
    tree = np.empty(2*(k-1), np.int64)
    nodes = np.full(k, -1, np.int64)
    count = 0
    for i in range(k):
        j = np.argmax(group == group[i])
        if nodes[j] < 0:
            nodes[j] = i
        else:
            tree[2*count], tree[2*count+1] = nodes[j], i
            nodes[j] = k+count
            count += 1
    linked = np.flatnonzero(nodes >= k)
    active = np.zeros(k, np.int64)
    masks = np.empty((2*len(linked)+1, k), np.int64)
    terms = np.empty((len(masks), 2), np.int64)
    union = -1
    for j in linked:
        active[group == group[j]] = 1
        if union < 0:
            union = nodes[j]
        else:
            tree[2*count], tree[2*count+1] = union, nodes[j]
            union = k+count
            count += 1
    end = 0
    for pole in range(2):
        if pole and len(linked) < 3:
            break  # These would repeat individual groups or the empty set.
        for j in linked:
            mask = (group == group[j]) ^ (pole*active)
            if 3 <= mask.sum() <= k-3:
                masks[end] = mask
                terms[end, 0], terms[end, 1] = pole, nodes[j]-k
                end += 1
    if len(linked) > 1 and 3 <= active.sum() <= k-3:
        masks[end] = active
        terms[end, 0], terms[end, 1] = 0, union-k
        end += 1
    parent = union
    for node in nodes:
        if 0 <= node < k and parent >= 0:
            tree[2*count], tree[2*count+1] = parent, node
            parent = k+count
            count += 1
    return tree, active, union-k, masks[:end], terms[:end]


@njit(inline="always")
def _units(probability, scaled):
    return probability if scaled else math.log(probability)


@njit
def _evidence(gl, bg, k):
    """Likelihoods indexed by the sum of allele codes 0, 1 and 3 (absent).

    Q is a convex average, no smaller than the least scaled likelihood.
    Use positive ordinary sums if even the maximum of its (k+1)²
    contributions must be normal. Each assignment is reconstructed by
    adding disjoint nonnegative subsets, never by cancelling the peak.
    Deeper observations keep the same operations in log units.
    """
    result = np.zeros(7)
    minimum, peak = gl.min(), gl.max()
    scaled = minimum-peak >= _LOG_TINY + 2.*math.log(k+1.)
    if scaled:
        result[:3] = np.exp(gl-peak)
        minimum -= peak
    else:
        result[:3] = gl
    r = bg[0] + .5*bg[1]
    a = bg[2] + .5*bg[1]
    for i in range(2):
        result[3+i] = _weighted(result[i], result[i+1], r, a, scaled)
    result[6] = _add(_weighted(result[0], result[2], bg[0], bg[2], scaled),
                      _mul(_units(bg[1], scaled), result[1], scaled), scaled)
    return result, minimum, scaled


@njit
def _neighbours(weights, bits, gl, scaled):
    """Q at the pole [0, 0], single flips [0, i+1] and pairs [i+1, j+1].

    Each unordered edge belongs to its larger endpoint. For i < j,
    edges ending before j see only the flip at i. Edges ending at j
    see the flip at j and one special edge with both endpoints flipped.
    Later edges see the flips on distinct smaller endpoints. Combine
    disjoint positive sums to avoid cancellation at extreme depth.
    """
    m = len(bits)
    k = m - 1
    zero = 0. if scaled else -np.inf
    two = 2. if scaled else _LOG_TWO
    answer = np.full((m, m), zero)
    single = np.empty(k)
    same = np.empty(k)
    flip = np.empty(k)

    # Prefixes with no flip (pole) or one flip (single).
    pole = zero
    for j in range(k):
        b = bits[j]
        base = _mul(weights[j, j], gl[2*b], scaled)
        other = _mul(weights[j, j], gl[2-2*b], scaled)
        for i in range(j):
            a = bits[i]
            w = _mul(two, weights[i, j], scaled)
            both = _mul(w, gl[2-a-b], scaled)
            answer[i+1, j+1] = _add(_add(single[i], other, scaled), both, scaled)
            single[i] = _add(_add(single[i], base, scaled), _mul(w, gl[1-a+b], scaled), scaled)
            same[i] = _mul(w, gl[a+b], scaled)
            flip[i] = _mul(w, gl[1+a-b], scaled)
            base = _add(base, same[i], scaled)
            other = _add(other, flip[i], scaled)
        single[j] = answer[0, j+1] = _add(pole, other, scaled)
        pole = _add(pole, base, scaled)
        base = other = zero
        for i in range(j-1, -1, -1):
            single[i] = _add(single[i], base, scaled)
            answer[i+1, j+1] = _add(answer[i+1, j+1], other, scaled)
            base = _add(base, same[i], scaled)
            other = _add(other, flip[i], scaled)

    # The unexplained slot k does not flip. For i < j, same[i] and
    # flip[i] collect edges from i to endpoints strictly beyond j.
    tail = _mul(weights[k, k], gl[6], scaled)
    pole = _add(pole, tail, scaled)
    for i in range(k):
        w = _mul(two, weights[i, k], scaled)
        same[i] = _mul(w, gl[3+bits[i]], scaled)
        flip[i] = _mul(w, gl[4-bits[i]], scaled)
        pole = _add(pole, same[i], scaled)
    answer[0, 0] = pole
    for j in range(k-1, -1, -1):
        b = bits[j]
        base = _add(tail, flip[j], scaled)
        for i in range(j):
            extra = _add(base, flip[i], scaled)
            answer[i+1, j+1] = _add(answer[i+1, j+1], extra, scaled)
            base = _add(base, same[i], scaled)
        answer[0, j+1] = _add(answer[0, j+1], base, scaled)
        tail = _add(_add(tail, same[j], scaled), _mul(weights[j, j], gl[2*b], scaled), scaled)
        base = zero
        for i in range(j-1, -1, -1):
            answer[i+1, j+1] = _add(answer[i+1, j+1], base, scaled)
            base = _add(base, same[i], scaled)
            w = _mul(two, weights[i, j], scaled)
            same[i] = _add(same[i], _mul(w, gl[bits[i]+b], scaled), scaled)
            flip[i] = _add(flip[i], _mul(w, gl[1-bits[i]+b], scaled), scaled)
    return answer


@njit
def _interior(packet, minimum, interior, scaled):
    """Bound E[log Q] on every remaining shell using the first two moments.

    In flip indicators z, Q = b + a'z + sum_{i<j} c_ij z_i z_j.
    At fixed distance d, center a and remove the row means from c.
    Its linear projection adds (d-1)/(k-2) times each centered row
    sum to a. The residual pairs have zero row sums and are orthogonal
    to the linear part. Sampling d names without replacement gives the
    two variance multipliers below.

    The quadratic interpolating log at the lower endpoint and tangent
    at mean+variance/(mean-min) lies below log (positive third derivative).
    Its expectation is the matching two-point law's mean log. This is
    exact on constant shells and on two values including the endpoint.
    """
    k = len(packet)-1
    largest = packet.max()
    peak = _log(largest, scaled)
    value = packet/largest if scaled else np.exp(packet-peak)
    base = value[0, 0]
    single = value[0, 1:] - base
    average = single.sum()/k
    row = np.zeros(k)
    for i in range(k):
        for j in range(i+1, k):
            value[i+1, j+1] -= base + single[i] + single[j]
            row[i] += value[i+1, j+1]
            row[j] += value[i+1, j+1]
    mixed = row.sum()/(k*(k-1))
    row = (row - (k-1)*mixed)/(k-2)
    residual = 0.
    for i in range(k):
        for j in range(i+1, k):
            residual += (value[i+1, j+1] - mixed - row[i] - row[j])**2
    lower = math.exp(minimum - peak)
    for d in range(3, k-2):
        mean = base + d*average + .5*d*(d-1)*mixed
        linear = 0.
        for i in range(k):
            linear += (single[i] - average + (d-1)*row[i])**2
        variance = d*(k-d)/(k*(k-1)) * (linear + (d-1)*(k-d-1)/((k-2)*(k-3))*residual)
        spread = mean-lower
        if spread > 0. and variance > 0.:
            weight = variance/(variance + spread*spread)
            interior[d] += weight*minimum + (1.-weight)*(peak+math.log(mean+variance/spread))
        else:
            interior[d] += peak + math.log(mean)


@njit
def _extension(outer, masks, extra):
    """Center a second pair of neighborhoods on the strongest exact state.

    Complementary poles give the same two neighborhoods. A tie between
    different moves cannot choose an orientation. Through five bits the
    original two neighborhoods already cover every assignment.
    """
    k = outer.shape[1]-1
    empty = np.empty(0, np.int64)
    if k <= 5:
        return empty
    peak = outer.max()
    if len(extra):
        peak = max(peak, extra.max())
    if max(outer[0, 0, 0], outer[1, 0, 0]) >= peak - _ROUNDING:
        return empty
    pairs = np.flatnonzero(np.maximum(outer[0], outer[1]) >= peak - _ROUNDING)
    linked = np.flatnonzero(extra >= peak - _ROUNDING)
    if len(pairs) + len(linked) != 1:
        return empty
    if len(linked):
        return masks[linked[0]]
    i, j = divmod(pairs[0], k+1)
    shift = np.zeros(k, np.int64)
    if i:
        shift[i-1] = 1
    shift[j-1] = 1
    return shift


@njit
def _promote(added, shift, masks, removed, removed_log, flip_rate):
    """Take newly exact states out of the original residual shells.

    The shifted neighborhoods are disjoint for k >= 6. Each state differs
    from its shifted pole in at most two bits. Tally the common pole once
    per distance and correct those endpoints, in O(k²) work and space
    without a length-k mask for each of the O(k²) assignments.
    """
    k = len(shift)
    for pole in range(2):
        fixed = shift ^ pole
        # Locate existing linked reversals in the shifted triangle.
        for mask in masks:
            delta = np.flatnonzero(fixed != mask)
            if len(delta) <= 2:
                i = 1+delta[0] if len(delta) == 2 else 0
                j = 1+delta[-1] if len(delta) else 0
                added[pole, i, j] = -np.inf
        count = np.zeros(k+1)
        distance = fixed.sum()
        for i in range(k+1):
            a = 1-2*fixed[i-1] if i else 0
            for j in range(i+1 if i else 0, k+1):
                b = 1-2*fixed[j-1] if j else 0
                d = distance + a + b
                if d < 3 or d > k-3:
                    added[pole, i, j] = -np.inf  # Covered at an original pole.
                elif added[pole, i, j] != -np.inf:
                    count[d] += 1.
                    removed_log[d] += added[pole, i, j]
                    if i:
                        flip_rate[d, i-1] += a
                    if j:
                        flip_rate[d, j-1] += b
        for d in range(3, k-2):
            removed[d] += count[d]
            for i in range(k):
                flip_rate[d, i] += count[d]*fixed[i]


@njit
def _marginals(outer, interior, mode, masks, extra, added, shift):
    """Add every covered assignment once, even where the two poles overlap."""
    k = len(mode)
    peak = max(outer[0, 0, 0], outer[1, 0, 0])
    for pole in range(2):
        if k >= 2 + pole:
            peak = max(peak, outer[pole, 0].max())
        if k >= 4 + pole:
            peak = max(peak, outer[pole].max())
    # Uniform over the remaining states at distance d. Subtract exact
    # log weights from the lower bound on the sum of log weights before
    # taking the new mean. Remove the same states from inclusion counts.
    removed = np.zeros(k+1)
    removed_log = np.zeros(k+1)
    flip_rate = np.zeros((k+1, k))
    for a in range(len(extra)):
        d = masks[a].sum()
        removed[d] += 1.
        removed_log[d] += extra[a]
        flip_rate[d] += masks[a]
        peak = max(peak, extra[a])
    if len(added):
        _promote(added, shift, masks, removed, removed_log, flip_rate)
        peak = max(peak, added.max())
    log_count = 0.
    for d in range(1, k-2):
        log_count += math.log((k-d+1)/d)
        if d >= 3:
            inverse = math.exp(-log_count)
            left = 1. - removed[d]*inverse
            # The remaining count is integral. Below half a state the
            # shell is exhausted, even with roundoff in the binomial.
            if left < .5*inverse:
                interior[d] = -np.inf
                continue
            interior[d] = log_count + math.log(left) + (interior[d]-removed_log[d]*inverse)/left
            flip_rate[d] = (d/k - flip_rate[d]*inverse)/left
            peak = max(peak, interior[d])
    total = 0.
    alt = np.zeros(k)
    for h in range(2 + len(added)):
        pole = h % 2
        table = outer if h < 2 else added
        center = mode if h < 2 else mode ^ shift
        mass = math.exp(table[pole, 0, 0]-peak)
        flip = np.zeros(k)
        if k >= 2 + pole:
            for i in range(k):
                flip[i] = math.exp(table[pole, 0, i+1]-peak)
                mass += flip[i]
        if k >= 4 + pole:
            for i in range(k):
                for j in range(i+1, k):
                    p = math.exp(table[pole, i+1, j+1]-peak)
                    mass += p
                    flip[i] += p
                    flip[j] += p
        total += mass
        for i in range(k):
            alt[i] += mass-flip[i] if center[i] ^ pole else flip[i]
    for a in range(len(extra)):
        mass = math.exp(extra[a]-peak)
        total += mass
        for i in range(k):
            if mode[i] ^ masks[a, i]:
                alt[i] += mass
    for d in range(3, k-2):
        mass = math.exp(interior[d]-peak)
        total += mass
        for i in range(k):
            alt[i] += mass * (1.-flip_rate[d, i] if mode[i] else flip_rate[d, i])
    return np.minimum(1., np.maximum(0., alt/total))


@njit
def _posterior(q, gl, bg, code, component, sample, mode, groups):
    k = code[-1]
    probability = np.full(k, .5)
    w = np.empty((k+1, k+1))
    for label in range(k):
        if component[label] != label:
            continue
        rows = np.flatnonzero(component == label)
        count = len(rows)
        size = count+1
        names = np.empty(size, np.int64)
        names[:count], names[count] = rows, k
        local = mode[rows]
        bits = np.empty(size, np.int64)
        bits[count] = 3
        weights = np.empty((size, size))
        outer = np.zeros((2, size, size))
        added = np.empty((0, 0, 0))
        center = local
        shift = np.empty(0, np.int64)
        interior = np.zeros(size)
        tree, active, union, masks, terms = _phase_plan(groups[rows])
        passes = 1 + int(np.any(terms[:, 0]))
        gains = np.zeros((passes, count-1))
        work = np.empty((2*count-1, 7))
        change = np.empty(count-1)
        extra = np.empty(len(terms))
        for visit in range(2):
            table = outer if visit == 0 else added
            # Only the pole and strict upper triangle are assignments.
            for i in range(1, size):
                table[:, i, :i+1] = -np.inf
            for n in range(len(q)):
                if sample[n] < 0 or component[sample[n]] != label:
                    continue
                _fold(q[n], code, w)
                dosage, minimum, scaled = _evidence(gl[n], bg[n], count)
                for i in range(size):
                    for j in range(size):
                        probability_ij = _units(w[names[i], names[j]], scaled)
                        if i != j:
                            probability_ij = _mul(probability_ij, .5 if scaled else -_LOG_TWO, scaled)
                        weights[i, j] = probability_ij
                for pole in range(2):
                    bits[:count] = center ^ pole
                    packet = _neighbours(weights, bits, dosage, scaled)
                    for i in range(size):
                        for j in range(0 if i == 0 else i+1, size):
                            table[pole, i, j] += _log(packet[i, j], scaled)
                    if not visit and count >= 6 and not pole:
                        _interior(packet, minimum, interior, scaled)
                if not visit and len(terms):
                    # Expand the symmetric dosage law on the ordered allele axis.
                    law = dosage[np.array([0, 1, 3, 1, 2, 4, 3, 4, 6])]
                    for pole in range(passes):
                        bits[:count] = local ^ (pole*active)
                        if scaled:
                            _reversals(weights, bits, law, tree, change, work, True)
                        else:
                            _reversals(weights, bits, law, tree, change, work, False)
                        gains[pole] += change
            if visit:
                break
            for i in range(len(terms)):
                pole, node = terms[i]
                extra[i] = outer[0, 0, 0] + gains[pole, node]
                if pole:
                    extra[i] += gains[0, union]
            shift = _extension(outer, masks, extra)
            if not len(shift):
                break
            center = local ^ shift
            added = np.zeros_like(outer)
        probability[rows] = _marginals(outer, interior, local, masks, extra, added, shift)
    return probability


@njit
def _support(q, gl, bg, code, sample, p):
    """Challenge bits with opposite calls and a one-copy dropout.

    Holding the partner marginal fixed, compare the two alleles. Terms
    not carrying the queried name cancel. Count a favourable individual
    at most once, using the original flank exposure. A lone homozygous
    observation cannot distinguish the named allele from allele loss.
    A convincing heterozygote can, when both copies are assigned and
    the partner has two independent homozygous witnesses.
    """
    k = len(p)
    w = np.empty((k+1, k+1))
    support = np.zeros(k)
    votes = np.zeros(k, np.int64)
    anchors = np.zeros(k, np.int64)
    opposite = np.zeros((k, k), np.bool_)
    for n in range(len(q)):
        if sample[n] < 0:
            continue
        _fold(q[n], code, w)
        likelihood, _, scaled = _evidence(gl[n], bg[n], k)
        heterozygote = gl[n, 1] - max(gl[n, 0], gl[n, 2]) >= _LOG_ODDS
        for i in range(k):
            if abs(p[i]-.5) <= _ROUNDING:
                continue
            bit = int(p[i] > .5)
            carrier = w[i, i] + w[i, k]
            ref = _weighted(likelihood[0], likelihood[3], w[i, i], w[i, k], scaled)
            alt = _weighted(likelihood[2], likelihood[4], w[i, i], w[i, k], scaled)
            for j in range(k):
                if i == j or w[i, j] == 0.:
                    continue
                carrier += w[i, j]
                pair = _units(w[i, j], scaled)
                a = _weighted(likelihood[0], likelihood[1], 1.-p[j], p[j], scaled)
                b = _weighted(likelihood[1], likelihood[2], 1.-p[j], p[j], scaled)
                ref = _add(ref, _mul(pair, a, scaled), scaled)
                alt = _add(alt, _mul(pair, b, scaled), scaled)
                if heterozygote and w[i, j] >= 1.-WITHHOLD:
                    if (p[j] if bit == 0 else 1.-p[j]) >= 1.-WITHHOLD:
                        opposite[i, j] = True
            contrast = _log(alt, scaled) - _log(ref, scaled)
            if carrier > _ROUNDING and contrast*(2*bit-1) > _ROUNDING:
                support[i] += carrier
                if carrier > .5 + _ROUNDING:
                    votes[i] += 1
                    if gl[n, 2*bit] > max(gl[n, 1], gl[n, 2-2*bit]) + _ROUNDING:
                        anchors[i] += 1
    witness = (votes >= 2) | (support >= 2. - _ROUNDING)
    for i in range(k):
        for j in range(k):
            if opposite[i, j] and anchors[j] >= 2 and votes[i]:
                witness[i] = True
    return support, witness


@njit(cache=True, nogil=True)
def _refit(q, gl, background, observed, owner, first, stop, calls, alt, support, witness):
    for t in range(first, stop):
        code = _aliases(owner[t])
        ratios, bg = gl[:, t], background[:, t]
        component, samples, mode, directed, pair, unary = _components(q, ratios, bg, observed[:, t], code)
        # A proposal tie (-1) is not proof that an allele is fair.
        # Average the two equivalent global REF/ALT conventions for
        # that tie. Swapping alleles interchanges these approximations.
        # Through five bits both cover every assignment already.
        unknown = mode < 0
        nominations = 1 + int(len(mode) > 5 and unknown.any())
        probability = np.zeros(len(mode))
        for pole in range(nominations):
            mode[unknown] = pole
            groups = _groups(pair.copy() if nominations > 1 else pair, unary, mode)
            probability += _posterior(q, ratios, bg, code, component, samples, mode, groups)
        probability /= nominations
        probability[~directed] = .5
        mass, eligible = _support(q, ratios, bg, code, samples, probability)
        for i in range(len(code)-1):
            row = code[i]
            p = probability[row]
            alt[i, t] = p
            support[i, t] = mass[row]
            witness[i, t] = eligible[row]
            calls[i, t] = int(p > .5) if eligible[row] and max(p, 1.-p) >= 1.-WITHHOLD else -1


def _tile_sites(samples, founders):
    # A bin shares one N × (K+1)² pair array. Bound only the extra
    # sample and founder rows per tile, leaving room in a 2 MiB lane.
    return max(1, 8192 // max(1, samples+founders))


def refit(q, log_ratio, background, observed, owner, *, map_work=map):
    """Refit one omitted interval with common flanking probabilities.

    q[N,K+1,K+1] contains ordered pair probabilities, unexplained last.
    Supply corrected log likelihood ratios and cohort dosage background
    [N,L,3], with observed[N,L] masking unavailable or omitted samples.
    Equal integer owner labels [K] or [L,K] share one allele at that site.
    Distinct labels can test a proposed separation of a duplicated row.
    All results are new [K,L] arrays. The caller owns the work map.

    Total work O(N L K²), private scratch O(N + K²) per concurrent tile.
    No state survives across sites. Conditioning on estimated flanks does
    not remove the selection effects of the original assembly.
    """
    q = _view(q, np.float64)
    gl = _view(log_ratio, np.float64)
    background = _view(background, np.float64)
    observed = _view(observed, np.bool_)
    n, length = observed.shape
    k = q.shape[1]-1
    if (q.shape != (n, k+1, k+1) or gl.shape != (n, length, 3) or background.shape != gl.shape
            or np.shape(owner) not in ((k,), (length, k))):
        raise ValueError("expected aligned pair, dosage, observation and owner axes")
    owner = _view(np.broadcast_to(owner, (length, k)), np.int64)
    shape = k, length
    result = SiteRefit(np.empty(shape, np.int8), np.empty(shape), np.empty(shape), np.empty(shape, bool))
    step = _tile_sites(n, k)

    def fit(first):
        _refit(q, gl, background, observed, owner, first, min(length, first+step),
               result.calls, result.alt_probability, result.support, result.witness)

    for _ in map_work(fit, range(0, length, step)):
        pass
    return result


@dataclass(frozen=True)
class Refreshed(SiteRefit):
    """Proposed replacements, never inputs to LocalContext.witness.

    split[K,L] marks original aliases with independently supported
    disagreement. disputed[K,L] marks unresolved copies which must not
    inherit a shared call. Coordinates concatenate the discovery blocks.
    Keep original local evidence separately, including when a target has
    no usable context and all its conditional calls are withheld.
    """

    split: np.ndarray
    disputed: np.ndarray


def _guards(bp, reach, grid):
    """Expand each omitted discovery block by the sample's measured reach.

    Entire adjacent bins that can share a molecule are also omitted.
    Search by physical bases, leaving propagation to the working map.
    """
    if not np.any(reach):
        return None
    left = bp[grid.starts]
    right = bp[np.r_[grid.starts[1:], len(bp)]-1]
    bounds = np.empty((len(reach), len(grid.spans), 2), np.int64)
    bounds[:, :, 0] = np.searchsorted(right, left[grid.spans[:, 0]] - reach[:, None])
    bounds[:, :, 1] = np.searchsorted(left, right[grid.spans[:, 1]-1] + reach[:, None], side="right")
    return bounds


def _outside_labels(paths, spans, guards):
    """Group exact path histories with the entire target interval erased.

    The two directions accumulate equivalence classes of prefixes and
    suffixes. Extend a class with the next label only after recording
    the outside prediction. Neighboring bins excluded for everyone
    cannot distinguish slots either. O(B K log K) work and O(H K)
    storage for B bins in H blocks, with no per-target chromosome scan.
    """
    starts, stops = spans.T if guards is None else (guards[:, :, 0].max(axis=0),
                                                    guards[:, :, 1].min(axis=0))
    result = np.empty((len(spans), paths.shape[1]), np.int64)

    def extend(previous, labels):
        return np.unique(np.stack((previous, labels)), axis=1, return_inverse=True)[1]

    # Both interval boundaries are monotone. Each partial class depends
    # on its predecessor, including on map plateaus and overlapping guards.
    prefix = np.zeros(paths.shape[1], np.int64)
    first = 0
    for h, start in enumerate(starts):
        for row in paths[first:start]:
            prefix = extend(prefix, row)
        result[h] = prefix
        first = start
    suffix = np.zeros_like(prefix)
    last = len(paths)
    for h in range(len(stops)-1, -1, -1):
        for row in paths[stops[h]:last][::-1]:
            suffix = extend(suffix, row)
        result[h] = extend(result[h], suffix)
        last = stops[h]
    return result


def _splits(group, calls):
    """A local label splits only when both alleles have a witness."""
    ref = np.zeros_like(calls, dtype=bool)
    alt = np.zeros_like(ref)
    np.logical_or.at(ref, group, calls == 0)
    np.logical_or.at(alt, group, calls == 1)
    return (ref & alt)[group]


def _refresh(q, log_ratio, background, observed, owners, exterior, failure):
    """Every path may have its own bit, even inside shared flanks.

    A repeated target label is the very hypothesis under test. Only
    identical exterior histories can pool carriers, and then only when
    every free marginal already supports the same allele. Keep those
    marginals unchanged. A group fit can supply carrier support but
    cannot impose identity on a locked heterozygote.
    """

    def fit(labels):
        proposed = refit(q, log_ratio, background, observed, labels)
        # Aliased slots share one posterior bit and one redraw chance.
        _, rows, index = np.unique(labels, return_index=True, return_inverse=True)
        p = proposed.alt_probability
        p[:] = _calibrated(p[rows], failure)[index]
        proposed.calls[np.maximum(p, 1.-p) < 1.-WITHHOLD] = -1
        blind = redraw_share(failure, len(rows)) == 1.
        proposed.witness[:, blind] = False
        proposed.support[:, blind] = 0.
        return proposed

    proposal = fit(np.arange(len(owners)))
    shared = np.bincount(exterior)[exterior, None] > 1
    if shared.any():
        p = proposal.alt_probability
        lo, hi = np.ones_like(p), np.zeros_like(p)
        np.minimum.at(lo, exterior, p)
        np.maximum.at(hi, exterior, p)
        agree = shared & ((lo[exterior] >= 1.-WITHHOLD) | (hi[exterior] <= WITHHOLD))
        if agree.any():
            pooled = fit(exterior)
            use = agree & (pooled.calls >= 0) & (pooled.calls == (p > .5))
            proposal.calls[use] = pooled.calls[use]
            proposal.witness[use] = True
            proposal.support[use] = pooled.support[use]

    # Inspect the original target labels only to identify replacements
    # that disagree with their shared row or have no supported owner.
    _, group = np.unique(owners, return_inverse=True)
    split = _splits(group, proposal.calls)
    repeated = np.bincount(group)[group, None] > 1
    disputed = (shared | repeated) & (proposal.calls < 0) & observed.any(axis=0)
    return proposal, split, disputed


@njit(cache=True, nogil=True)
def _owner_pairs(pairs, assignment, k):
    """Push ordered pairs onto owners. The unexplained state remains last."""
    address = np.empty(len(assignment)+1, np.int64)
    address[:-1] = assignment
    address[-1] = k
    out = np.zeros((len(pairs), k+1, k+1))
    for n in range(len(pairs)):
        for i, a in enumerate(address):
            for j, b in enumerate(address):
                out[n, a, b] += pairs[n, i, j]
    return out


def _proposal(data, blocks, grid, panel, map_work, interval=None, *, transmission=None):
    return _omissions(data, blocks, grid, panel, map_work, interval, transmission, False)[0]


def _omissions(data, blocks, grid, panel, map_work, interval, transmission, flanks):
    """Refit owner alleles using the ordered pairs outside each omitted span.

    A transmitted row can copy different owners within one bin. Its path
    determines the cavity, while the assigned owners share the allele.
    Assignments use concatenated retained-site order, as do the results.
    """
    indices = np.concatenate([b.indices for b in blocks])
    k = len(panel.frequency)
    shape = k, len(indices)
    result = Refreshed(np.full(shape, -1, np.int8), np.full(shape, .5), np.zeros(shape),
                       np.zeros(shape, bool), np.zeros(shape, bool), np.zeros(shape, bool))
    emitted, assignment = (panel, None) if transmission is None else transmission
    if len(blocks) == 1:
        # No independent witness, but donor scoring still needs both exterior messages.
        return result, grid.messages(emitted, flanks=True) if flanks else None
    guards = _guards(data.bp[indices], data.reach_bp, grid)
    exterior = _outside_labels(panel.paths, grid.spans, guards)
    block_id = np.repeat(np.arange(len(grid.spans)), np.diff(grid.spans).ravel())
    messages = grid.messages(emitted, spans=grid.spans, guards=guards, flanks=flanks)
    cavity = messages.cavity
    failure = np.concatenate([b.selected.failure_probability for b in blocks])
    p = np.r_[(1.-grid.mass)*emitted.frequency, grid.mass]
    neutral = np.outer(p, p)
    stops = np.r_[grid.starts[1:], len(indices)]
    # The ordered caller map bounds outstanding bins. All tiles up to
    # the next assignment change share one N × (K+1)² pair buffer.
    step = _tile_sites(len(cavity), k)
    targets = range(len(stops)) if interval is None else range(*interval)

    def tiles():
        for b in targets:
            first, stop = grid.starts[b], stops[b]
            # Push the neutral draw through the identical assignment.
            source = _view(np.concatenate((cavity[:, b], neutral[None])), np.float64)
            ends = (stop,)
            if assignment is not None:
                rows = assignment[first:stop]
                changes = np.any(rows[1:] != rows[:-1], axis=1)
                ends = np.r_[first+1+np.flatnonzero(changes), stop]
            for end in ends:
                pairs = source
                if assignment is not None:
                    pairs = _owner_pairs(source, _view(assignment[first], np.int64), k)
                q = pairs[:-1]
                anchored = np.max(np.abs(q-pairs[-1]), axis=(1, 2)) > _ROUNDING
                if anchored.any():
                    for start in range(first, end, step):
                        yield q, anchored, b, slice(start, min(end, start+step))
                first = end

    def refresh(tile):
        q, anchored, b, out = tile
        positions = indices[out]
        seen = data.observed[:, positions] & anchored[:, None]
        update, split, disputed = _refresh(q, data.log_ratio[:, positions], data.background[:, positions],
                                           seen, panel.paths[b], exterior[block_id[b]], failure[out])
        result.calls[:, out] = update.calls
        result.alt_probability[:, out] = update.alt_probability
        result.support[:, out] = update.support
        result.witness[:, out] = update.witness
        result.split[:, out] = split
        result.disputed[:, out] = disputed

    for _ in map_work(refresh, tiles()):
        pass
    return result, replace(messages, cavity=None) if flanks else None


def feedback(data, blocks, grid, panel, *, map_work=map):
    """Re-estimate target content from read-excluded flanks and target reads.

    Blocks follow grid.spans and have absolute retained indices. Paths
    use local row labels per bin. The fitted path and redraw frequencies
    are held fixed. Each conditional update replaces the previous one.
    Compare alternatives on the original observations, never by adding
    the refit as independent evidence. Return a Refreshed on K × L.
    """
    return _proposal(data, blocks, grid, panel, map_work)


def _ordinary(data, blocks, grid, panel, map_work, *, donors=False):
    """One sweep at the fitted frequencies for all requests on the original bins."""
    from .path_tract import bracket

    ordinary, messages = _omissions(data, blocks, grid, panel, map_work, None, None, donors or len(blocks) > 2)
    first, stop, _ = bracket(grid, panel, messages) if len(blocks) > 2 else (0, 0, 0.)
    return (ordinary, first, stop), messages


def challenge(data, blocks, grid, panel, *, map_work=map):
    proposal = _ordinary(data, blocks, grid, panel, map_work)[0]
    return _complete(data, blocks, grid, panel, map_work, proposal)


def _complete(data, blocks, grid, panel, map_work, proposal, *, base=None):
    """Compare ordinary and tract-wide revisions for selection and release.

    If both flanks point away from an inferred detour, omitting just one
    block can use the rest of the same error to confirm it. Enlarge the
    nominated tract to complete discovery blocks. Keep the original grid
    for scoring, including all physical within-block source transitions.
    """
    from .path_revision import compare

    ordinary, first, stop = proposal
    span = joint = None
    if stop:
        lo = np.searchsorted(grid.spans[:,1], first, side="right")
        hi = np.searchsorted(grid.spans[:,0], stop)
        if 1 < hi-lo < len(blocks):
            span = int(grid.spans[lo,0]), int(grid.spans[hi-1,1])
            partition = np.vstack((grid.spans[:lo], span, grid.spans[hi:]))
            joint = _proposal(data, blocks, replace(grid, spans=partition), panel, map_work, span)
    return compare(data, blocks, grid, panel, ordinary, joint, span, base=base)
