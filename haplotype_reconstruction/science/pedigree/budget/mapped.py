"""Calibrated transmission rankings conditional on complete competitor search."""
import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from . import parameters as col
from .parameters import KIND_PAIR, KIND_UNRESOLVED, OPEN_BETA, RETENTION_BETA, TRIO_BETA
from .scan import _scan_phase1_row
from .similarity import conflict, match

# ERROR to SPAN describe comparisons with other pairs at withdrawal.
TRIO, OPEN, RETAIN, ERROR, CONFLICT, LEAD, SPAN, SINGLE_PATH, EITHER_PATH = range(9)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _conflict(d, child, parent):
    mass = d[child, parent, col.D_KNOWN]
    return d[child, parent, col.D_INCOMPATIBLE] / mass if mass > 0.0 else 0.0


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _copy(evidence, t, x, a, b):
    return (min(conflict(evidence, t, x, a), conflict(evidence, t, x, b)),
            max(match(evidence, t, x, a), match(evidence, t, x, b)))


@kernel(overloads=(), cache=True, nogil=True)
def _mass(raw, evidence, t, i, p, q):
    """Conflict and affirmative support on the same diploid comparison as the scan."""
    x, y = raw[i, t]
    a, b = raw[p, t]
    if min(x, y, a, b) < 0:
        return 0.0, 0.0
    xa, xs = _copy(evidence, t, x, a, b)
    ya, ys = _copy(evidence, t, y, a, b)
    if q < 0:
        return min(xa, ya), max(xs, ys)
    u, v = raw[q, t]
    if min(u, v) < 0:
        return 0.0, 0.0
    xu, xt = _copy(evidence, t, x, u, v)
    yu, yt = _copy(evidence, t, y, u, v)
    return min(max(xa, yu), max(ya, xu)), max(min(xs, yt), min(ys, xt))


@kernel(overloads=(), cache=True, nogil=True)
def _support(raw, evidence, intervals, i, a, b, support):
    """A distance is callable only if both endpoints give local SNP evidence."""
    span = loss = 0.0
    observed = False
    for t in range(len(intervals)):
        error, fit = _mass(raw, evidence, t, i, a, b)
        # Accumulate conflict in the original units. Reconstructing it
        # from the rate and coverage can round a tie into a positive lead.
        loss += error
        if b >= 0 and min(raw[i, t, 0], raw[i, t, 1]) < 0:
            # A hemizygous child in the scan needs just one explanation.
            # Charge that conflict, but give no joint diploid support.
            x = max(raw[i, t, 0], raw[i, t, 1])
            if x >= 0 and min(raw[a, t, 0], raw[a, t, 1], raw[b, t, 0], raw[b, t, 1]) >= 0:
                left, _ = _copy(evidence, t, x, raw[a, t, 0], raw[a, t, 1])
                right, _ = _copy(evidence, t, x, raw[b, t, 0], raw[b, t, 1])
                loss += min(left, right)
        support[t] = fit
        if observed and error + fit > 0.0:
            span += intervals[t - 1]
        observed = error + fit > 0.0
    return span, loss


@kernel(overloads=(), cache=True, nogil=True)
def _crosses_map(raw, evidence, i, donor, cuts):
    """Recheck a forced exchange if a map plateau divides a component.

    Reuse the scan's resolution intervals on the two relevant rows only.
    A change between bins at the same map position supplies no exchange.
    """
    if not len(cuts):
        return True
    rows = np.empty((2, raw.shape[1], 2), dtype=np.int16)
    rows[0] = raw[i]
    rows[1] = raw[donor]
    dyad = np.zeros((2, 2, col.D_DONOR_HET + 1))
    dip = np.zeros((2, 2), np.int32)
    hemi = np.zeros((2, 2), np.int32)
    _scan_phase1_row(0, rows, cuts, evidence, dyad, dip, hemi, np.empty((0, 0), np.int32))
    return dyad[0, 1, col.D_FORCED_EXCHANGES] > 0.0


@kernel(overloads=(), cache=True, nogil=True)
def _distinguished(raw, evidence, i, a, b, support, loss):
    """Prove a lead on common evidence against every alternative identity.

    The overlap of focal support and rival conflict has mass at least
    max(0, support + conflict - 1). Charge all focal conflict against
    that lower bound, including bins missed by the rival. This conservative
    comparison stops as soon as the rival is excluded.
    """
    for p in range(len(raw)):
        if p == i:
            continue
        for q in range(-1 if b < 0 else 0, 0 if b < 0 else p):
            if q == i or (p == a and q == b) or (p == b and q == a):
                continue
            lead = 0.0
            for t in range(len(support)):
                if support[t] > 0.0:
                    error, _ = _mass(raw, evidence, t, i, p, q)
                    lead += max(0.0, support[t] + error - 1.0)
                    if lead > loss:
                        break
            if lead <= loss:
                return False
    return True


@kernel(overloads=(), cache=True, nogil=True)
def _inheritance_information(support, intervals, chromosome_ends, either):
    """Negative log probability of grandparent origin at fixed endpoints.

    Condition on one unobserved carrier, or two for an open count.
    Start once per chromosome with support. A missing endpoint or a
    component break contributes no transition information. Since the
    endpoints themselves depend on observed support, use the result only
    to screen proposals before empirical calibration.
    """
    information = 0.0
    start = 0
    for end in chromosome_ends:
        seen = False
        one = two = 0.0
        for t in range(start, end):
            if support[t] <= 0.0:
                continue
            if not seen:
                seen = True
                if either:
                    # Independent meioses give zero, one or two copies
                    # with probabilities 1/4, 1/2 and 1/4. Exclude zero.
                    information -= math.log(0.75)
                    one, two = 2.0 / 3.0, 1.0 / 3.0
                else:
                    information += math.log(2.0)
            elif support[t - 1] > 0.0 and intervals[t - 1] > 0.0:
                switch = -0.5 * math.expm1(-2.0 * intervals[t - 1])
                if either:
                    # Keep both ways a single copy can persist, including
                    # the case where the two transmissions change together.
                    stay = 1.0 - switch
                    mixed = stay * switch
                    next_one = one * (stay * stay + switch * switch) + two * 2.0 * mixed
                    next_two = one * mixed + two * stay * stay
                    survival = next_one + next_two
                    information -= math.log(survival)
                    one = next_one / survival
                    two = 1.0 - one
                else:
                    information -= math.log1p(-switch)
        start = end
    return information


@kernel(overloads="i16[3], f64[1], f64[2], i32[2], f64[3], f64[1]*2, f64[2], f64[1]*2, (i64[1]*2, f64[1]*2), i64[1]*2",
        cache=True, nogil=True, parallel=True)
def ranks(raw, intervals, x, pair, d, best, runner, containing, mismatch, coverage, local, cuts, chromosome_ends):
    """Accumulate working Morgans across typed endpoints within each component.

    Multiplying the observable span by the comparison's graded support fraction
    estimates informative exposure. This assumes the missing information is
    distributed like the callable map. It does not count linked bins as trials.
    """
    n, bins = raw.shape[:2]
    evidence = np.zeros((n, 9))
    for ii in prange(n):
        i = np.int64(ii)
        evidence[i, TRIO] = evidence[i, OPEN] = -np.inf
        a, b = pair[i, 0], pair[i, 1]
        p = int(x[i, col.X_SINGLE_DONOR])
        support = np.empty(bins)
        if a >= 0 and b >= 0:
            trio_m, loss = _support(raw, local, intervals, i, a, b, support)
            err = mismatch[i]
            gap = max(0.0, runner[i] - best[i])
            reverse = min(containing[a, i], containing[b, i])
            known = min(d[i, a, col.D_KNOWN], d[i, b, col.D_KNOWN]) / bins
            m = trio_m * min(known, coverage[i])
            worst = max(_conflict(d, i, a), _conflict(d, i, b))
            separation = _conflict(d, a, b)
            exposed = min(d[i, a, col.D_EXPOSED], d[i, b, col.D_EXPOSED]) / bins
            exchanges = min(d[i, a, col.D_FORCED_EXCHANGES], d[i, b, col.D_FORCED_EXCHANGES])
            evidence[i, ERROR] = err
            evidence[i, CONFLICT] = worst
            evidence[i, LEAD] = gap
            # The fitted peer contrasts use raw callable length. Only the
            # individual's score discounts this length by graded support.
            evidence[i, SPAN] = trio_m if m > 0.0 else 0.0
            # The reverse sentinel exceeds one when the alternative was not observable.
            # Smoothing alone can favour the less missing of two equally
            # compatible pairs. Require an observed advantage as well.
            if (m > 0.0 and gap > 0.0 and runner[i] <= 1.0
                    and reverse > 0.0 and max(containing[a, i], containing[b, i]) <= 1.0
                    and separation > 0.0):
                w = TRIO_BETA
                evidence[i, TRIO] = (
                    -w[0] * math.sqrt(err) + w[1] * math.sqrt(min(1.0, gap))
                    + w[2] * math.sqrt(reverse) - w[3] * math.sqrt(worst)
                    + w[4] * math.sqrt(separation) + w[5] * known + w[6] * math.log1p(m)
                    - w[7] * math.sqrt(err * m) + w[8] * math.asinh(m * min(1.0, gap)) + w[9]
                )
                if evidence[i, TRIO] >= col.TRIO_BOUNDARY and not _distinguished(
                    raw, local, i, a, b, support, loss
                ):
                    evidence[i, TRIO] = -np.inf
                if evidence[i, TRIO] >= col.TRIO_BOUNDARY:
                    evidence[i, SINGLE_PATH] = _inheritance_information(
                        support, intervals, chromosome_ends, False
                    )
            # The remaining terms use the other pairs present at withdrawal.
            v = RETENTION_BETA
            evidence[i, RETAIN] = (
                v[0] * math.sqrt(min(1.0, gap)) - v[1] * math.sqrt(worst)
                + v[2] * math.sqrt(separation) + v[3] * exposed + v[4] * math.asinh(exchanges)
                + v[5] * math.log1p(m) - v[6] * math.sqrt(err * m)
                + v[7] * math.asinh(m * min(1.0, gap)) + v[8] * math.asinh(x[i, col.X_PAIR_NOVELTY])
                + v[9] * math.asinh(x[i, col.X_PAIR_EXCHANGE_DIFF])
                + v[10] * math.asinh(x[i, col.X_PAIR_REPEAT]) + v[11] * math.sqrt(x[i, col.X_PANEL_ERROR])
            )

        # Independent assortment alone cannot distinguish direct transfer
        # from an unsampled sibling pair transmitting a grandparent's copies.
        if p >= 0 and d[i, p, col.D_FORCED_EXCHANGES] > 0.0 and d[i, p, col.D_KNOWN] > 0.0:
            donor_m, _ = _support(raw, local, intervals, i, p, -1, support)
            if donor_m <= 0.0:
                continue
            conflict = _conflict(d, i, p)
            alternative = 1.0
            for j in range(n):
                if j != i and j != p:
                    alternative = min(alternative, _conflict(d, i, j))
            # A missing comparison cannot exclude a rival parent.
            if alternative > conflict:
                m = donor_m * (d[i, p, col.D_KNOWN] / bins)
                changes = d[p, i, col.D_DONOR_CHANGES] - d[i, p, col.D_DONOR_CHANGES]
                u = OPEN_BETA
                evidence[i, OPEN] = (
                    -u[0] * math.sqrt(conflict) + u[1] * d[i, p, col.D_EXPOSED] / bins
                    - u[2] * math.asinh(d[p, i, col.D_FORCED_EXCHANGES]) + u[3] * math.asinh(changes)
                    + u[4] * math.sqrt(alternative) + u[5] * math.log1p(m) - u[6] * math.sqrt(m * conflict)
                    + u[7] * math.asinh(m * alternative) + u[8] * math.asinh(x[i, col.X_SINGLE_FAMILY_VOTES]) + u[9]
                )
                if evidence[i, OPEN] >= col.OPEN_BOUNDARY and (
                    not _crosses_map(raw, local, i, p, cuts)
                    or not _distinguished(raw, local, i, p, -1, support, d[i, p, col.D_INCOMPATIBLE])
                ):
                    evidence[i, OPEN] = -np.inf
                if evidence[i, OPEN] >= col.OPEN_BOUNDARY:
                    evidence[i, EITHER_PATH] = _inheritance_information(
                        support, intervals, chromosome_ends, True
                    )
    return evidence


@kernel(overloads=(), cache=True, nogil=True)
def withdraw(evidence, kind, edges, broken):
    """Compare each pair with the same peer population before removing any pair."""
    if not len(evidence):
        return
    totals = np.zeros(3)
    count = 0
    for i in range(len(kind)):
        if kind[i] == KIND_PAIR and evidence[i, SPAN] > 0.0:
            count += 1
            for j in range(3):
                totals[j] += evidence[i, ERROR + j]
    w = RETENTION_BETA
    for i in range(len(kind)):
        if kind[i] != KIND_PAIR or evidence[i, SPAN] <= 0.0:
            continue
        log_odds = evidence[i, RETAIN] + w[18] * math.log(count) + w[22]
        if count > 1:
            for j in range(3):
                local = evidence[i, ERROR + j]
                peer = max(0.0, (totals[j] - local) / (count - 1))
                log_odds += w[12 + j] * math.sqrt(peer)
                if local + peer > 0.0:
                    log_odds += w[15 + j] * (local - peer) / (local + peer)
                contrast = math.sqrt(local) - math.sqrt(peer)
                log_odds += w[19 + j] * contrast * math.sqrt(evidence[i, SPAN])
        if log_odds <= 0.0:
            kind[i] = KIND_UNRESOLVED
            edges[i, 0] = edges[i, 1] = -1
            broken[i] = True
