"""Block certificates: exact null slot, 2-state parent painting-failure envelope, and relaxed uncertain parental alleles.
Method: docs/methods/pedigree.md#candidate-panel
"""

import math

import numpy as np
from numba import prange

from ...core.kernels import kernel
from .forward import pair_site_likelihood, site_likelihood
from .kernels.bounds import OVERLOADS
from .numerical_parameters import CERTIFICATE_GL_ULPS

EPS = np.finfo(float).eps


@kernel(overloads=OVERLOADS["certificates.vector_bridge"], cache=True, nogil=True)
def vector_bridge(current, stay, alpha, beta, row_arm, column_arm, pivot, branch, excursion):
    """The existing cancellation-free bridge on a single vector, O(K)."""
    n = len(current)
    out = np.empty(n)
    if branch == 3:
        left = right = 0.0
        for source in range(pivot):
            left += current[source] * alpha[source]
        for source in range(n - 1, pivot, -1):
            right += current[source] * alpha[source]
        for dest in range(n):
            value = stay[dest] * current[dest]
            if dest == pivot:
                value += left + right
            out[dest] = value + current[pivot] * row_arm[dest]
    else:
        prefix = np.zeros(n + 1)
        suffix = np.zeros(n + 1)
        for source in range(n):
            prefix[source + 1] = prefix[source] + current[source] * alpha[source]
        for source in range(n - 1, -1, -1):
            suffix[source] = suffix[source + 1] + current[source] * alpha[source]
        column = 0.0
        if pivot >= 0:
            for source in range(n):
                column += current[source] * column_arm[source]
        for dest in range(n):
            value = stay[dest] * current[dest] + beta[dest] * (prefix[dest] + suffix[dest + 1])
            if pivot >= 0:
                value += current[pivot] * row_arm[dest]
                if dest == pivot:
                    value += column
            out[dest] = value
    if excursion > 0:
        share = excursion * np.sum(current) / n
        out = (1.0 - excursion) * out + share
    return out


@kernel(overloads=OVERLOADS["certificates.dense_bridges"], cache=True, parallel=True, nogil=True)
def dense_bridges(stay, alpha, beta, row_arm, column_arm, pivot, branch, excursion):
    n, bins, k = stay.shape
    out = np.empty((n, bins, k, k))
    for item in prange(n * bins):
        p, b = item // bins, item % bins
        for source in range(k):
            unit = np.zeros(k)
            unit[source] = 1.0
            out[p, b, source] = vector_bridge(
                unit,
                stay[p, b],
                alpha[p, b],
                beta[p, b],
                row_arm[p, b],
                column_arm[p, b],
                pivot[p, b],
                branch[p, b],
                excursion[p, b],
            )
    return out


@kernel(overloads=OVERLOADS["certificates.scale_common"], cache=True, parallel=True, nogil=True)
def scale_common(common):
    """(emission bounds relative to each child and bin's largest log bound [n, B, 2, S, S], that largest log bound
    [n, B]; 0 where none is finite)."""
    count, bins, layers, k, _ = common.shape
    scaled = np.empty((count, bins, layers, k, k))
    scales = np.zeros((count, bins))
    for task in prange(count * bins):
        ci, b = task // bins, task % bins
        maximum = -np.inf
        for z in range(layers):
            for s in range(k):
                for t in range(k):
                    x = common[ci, b, z, s, t]
                    if np.isfinite(x) and x > maximum:
                        maximum = x
        if not np.isfinite(maximum):
            maximum = 0.0
        scales[ci, b] = maximum
        for z in range(layers):
            for s in range(k):
                for t in range(k):
                    x = common[ci, b, z, s, t]
                    scaled[ci, b, z, s, t] = math.exp(x - maximum) if np.isfinite(x) else np.nan
    return scaled, scales


@kernel(overloads=OVERLOADS["certificates.block_upper"], cache=True, parallel=True, nogil=True)
def block_upper(
    children,
    first,
    stop,
    refs,
    tv,
    mass,
    ref_mass,
    pi_lo,
    pi_hi,
    pi_tv,
    pi_mass,
    pi_ref_mass,
    p01_min,
    p01_max,
    p10_min,
    p10_max,
    null_diag,
    null_off,
    null_frequency,
    pi,
    stay,
    alpha,
    beta,
    row_arm,
    column_arm,
    pivot,
    branch,
    excursion,
    scaled,
    scales,
):
    """Sound 2S x S backward upper-bound envelope for the 2-state PRESERVE_BG M1 HMM over block [first, stop).

    For every candidate p in group g and every bin boundary k = b - 1:
      - slot 2 advances backward via the exact child null kernel on both z=0 and z=1;
      - z=1 slot 1 stays via the exact child null kernel (null1) and re-attaches via the groupwise upper bound on
        R_{p, b}(s, .) = pi[p, b, s] 1_{.=s} + (1 - pi[p, b, s]) pi[p, b, .];
      - z=0 slot 1 stays via the reference bridge + TV/mass envelope (b0_hat) and detaches via exact null1;
      - the linear mixtures in p01 in [p01_min, p01_max] and p10 in [p10_min, p10_max] take their exact endpoint
        maxima.
    """
    groups = len(refs)
    k = scaled.shape[4]
    output = np.empty((len(children), groups))
    for task in prange(len(children) * groups):
        ci, g = task // groups, task % groups
        c = children[ci]
        p = refs[g]
        score = 0.0
        value = np.empty((2, k, k))
        work = np.empty_like(value)
        null1 = np.empty((k, k))
        ref = np.empty((k, k))
        prefix = np.empty((k + 1, k))
        suffix = np.empty_like(prefix)
        arm = np.empty(k)
        lo_v = np.empty(k)
        hi_v = np.empty(k)
        sum_v = np.empty(k)
        e_ref = np.empty(k)
        value[:] = 1.0
        for b in range(stop - 1, first - 1, -1):
            local = b - first
            for z in range(2):
                for s in range(k):
                    for t in range(k):
                        value[z, s, t] *= scaled[ci, b, z, s, t]
            score += scales[ci, b]
            if b:
                boundary = b - 1
                # Slot 2 null kernel (exact on both z=0 and z=1): every term is nonnegative.
                keep = null_diag[c, boundary] - null_off[c, boundary]
                move = k * null_off[c, boundary]
                for z in range(2):
                    for s in range(k):
                        total = 0.0
                        for t in range(k):
                            total += null_frequency[c, b, t] * value[z, s, t]
                        for t in range(k):
                            work[z, s, t] = keep * value[z, s, t] + move * total
                # Slot 1 detached null backward (exact on work[1]).
                for t in range(k):
                    total = 0.0
                    for s in range(k):
                        total += null_frequency[c, b, s] * work[1, s, t]
                    for s in range(k):
                        null1[s, t] = keep * work[1, s, t] + move * total
                # Slot 1 reference bridge backward and column statistics on work[0].
                piv = pivot[p, boundary]
                kind = branch[p, boundary]
                for t in range(k):
                    lo_v[t] = np.inf
                    hi_v[t] = 0.0
                    sum_v[t] = 0.0
                    arm[t] = 0.0
                    e_ref[t] = 0.0
                    for s in range(k):
                        w0 = work[0, s, t]
                        if w0 < lo_v[t]:
                            lo_v[t] = w0
                        if w0 > hi_v[t]:
                            hi_v[t] = w0
                        sum_v[t] += w0
                        e_ref[t] += pi[p, b, s] * w0
                        if piv >= 0:
                            arm[t] += row_arm[p, boundary, s] * w0
                if kind == 3:
                    for s in range(k):
                        for t in range(k):
                            ref[s, t] = stay[p, boundary, s] * work[0, s, t]
                            if s == piv:
                                ref[s, t] += arm[t]
                            else:
                                ref[s, t] += alpha[p, boundary, s] * work[0, piv, t]
                else:
                    prefix[0, :] = 0.0
                    suffix[k, :] = 0.0
                    for s in range(k):
                        for t in range(k):
                            prefix[s + 1, t] = prefix[s, t] + beta[p, boundary, s] * work[0, s, t]
                    for s in range(k - 1, -1, -1):
                        for t in range(k):
                            suffix[s, t] = suffix[s + 1, t] + beta[p, boundary, s] * work[0, s, t]
                    for s in range(k):
                        for t in range(k):
                            x = stay[p, boundary, s] * work[0, s, t] + alpha[p, boundary, s] * (
                                prefix[s, t] + suffix[s + 1, t]
                            )
                            if piv >= 0:
                                x += column_arm[p, boundary, s] * work[0, piv, t]
                                if s == piv:
                                    x += arm[t]
                            ref[s, t] = x
                ex = excursion[p, boundary]
                e01_lo = p01_min[g, local]
                e01_hi = p01_max[g, local]
                e10_lo = p10_min[g, local]
                e10_hi = p10_max[g, local]
                pm = pi_mass[g, local]
                prm = pi_ref_mass[g, local]
                ptv = pi_tv[g, local]
                for t in range(k):
                    span = hi_v[t] - lo_v[t]
                    e_bound = e_ref[t] / prm + ptv * span if np.isfinite(ptv) else hi_v[t]
                    e_hat = pm * (hi_v[t] if hi_v[t] < e_bound else e_bound)
                    for s in range(k):
                        r = ref[s, t]
                        if ex > 0.0:
                            r = (1.0 - ex) * r + ex * sum_v[t] / k
                        t_val = tv[g, local, s]
                        bounded = r / ref_mass[g, local, s] + t_val * span if np.isfinite(t_val) else hi_v[t]
                        b0_hat = mass[g, local, s] * (hi_v[t] if hi_v[t] < bounded else bounded)

                        w0 = work[0, s, t]
                        pl = pi_lo[g, local, s]
                        ph = pi_hi[g, local, s]
                        r_a = pl * w0 + (1.0 - pl) * e_hat
                        r_b = ph * w0 + (1.0 - ph) * e_hat
                        r0_hat = r_a if r_a >= r_b else r_b

                        n1 = null1[s, t]
                        v0_a = (1.0 - e01_lo) * b0_hat + e01_lo * n1
                        v0_b = (1.0 - e01_hi) * b0_hat + e01_hi * n1
                        value[0, s, t] = v0_a if v0_a >= v0_b else v0_b

                        v1_a = (1.0 - e10_lo) * n1 + e10_lo * r0_hat
                        v1_b = (1.0 - e10_hi) * n1 + e10_hi * r0_hat
                        value[1, s, t] = v1_a if v1_a >= v1_b else v1_b
            maximum = np.max(value)
            if maximum <= 0.0 or not np.isfinite(maximum):
                score = np.inf
                break
            value /= maximum
            score += math.log(maximum)
        output[ci, g] = score
    return output


@kernel(overloads=OVERLOADS["certificates.global_common_logs"], cache=True, parallel=True, nogil=True)
def global_common_logs(children, state_alt, gl, coefficient, indices, starts, stops, mismatch):
    """Per-child, per-bin log emission bounds [n, B, 2, S, S]:
    layer 0 (z=0 parent bridge) relaxes uncertain parental alleles (including candidate-specific BACKGROUND) to [0, 1];
    layer 1 (z=1 detached null) uses the exact unconditioned state_alt law (identical to M0)."""
    bins = starts.shape[1]
    k = len(state_alt)
    last = k - 1
    result = np.empty((len(children), bins, 2, k, k))
    for item in prange(len(children) * bins):
        ci, b = item // bins, item % bins
        c = children[ci]
        for s in range(k):
            for t in range(k):
                total0 = 0.0
                total1 = 0.0
                same_named = s == t and s < last
                for slot in range(starts[c, b], stops[c, b]):
                    site = indices[slot]
                    a = state_alt[s, site]
                    other = state_alt[t, site]
                    pad = CERTIFICATE_GL_ULPS * EPS * max(1.0, 3.0 * np.max(gl[c, site]))
                    if s < last and (a == 0.0 or a == 1.0):
                        val = math.log(site_likelihood(gl[c, site], coefficient[c, site], a, other, mismatch) + pad)
                        total0 += val
                        total1 += val
                    else:
                        if same_named:
                            like0 = max(
                                site_likelihood(gl[c, site], coefficient[c, site], 0.0, 0.0, mismatch),
                                site_likelihood(gl[c, site], coefficient[c, site], 1.0, 1.0, mismatch),
                            )
                        else:
                            like0 = max(
                                site_likelihood(gl[c, site], coefficient[c, site], 0.0, other, mismatch),
                                site_likelihood(gl[c, site], coefficient[c, site], 1.0, other, mismatch),
                            )
                        like1 = pair_site_likelihood(
                            gl[c, site], coefficient[c, site], a, other, mismatch, same_named
                        )
                        total0 += math.log(like0 + pad)
                        total1 += math.log(like1 + pad)
                result[ci, b, 0, s, t] = total0
                result[ci, b, 1, s, t] = total1
    return result
