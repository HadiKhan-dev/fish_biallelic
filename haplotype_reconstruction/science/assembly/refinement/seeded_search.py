"""Seeded window search with shared max-plus messages.

N denotes samples, W units, B total bins, R the largest row alphabet, Q=K(K+1)/2
pair states, P<=N+1 distinct wishes, L=1+SEED_STARTS+INTERVAL_SEED_STARTS,
and I=LOCAL_ITERATIONS. Candidate count C<=W R. All scores are nats.

The state after bin t contains focal_values[K] and bin_maxima[0:t+1].
A fixed suffix is a max-plus covector (beta, gamma, const): its value is
max(const, max_c focal_values[c]+beta[c], max_j bin_maxima[j]+gamma[j]).
Forward states and backward covectors of the incumbent score restrictions and
single-unit moves without repeating the unchanged parts of each path.

Relevant sample wishes and their restrictions provide six starts each, besides
the incumbent. Exact single-unit ascent selects the best endpoint in canonical
content order. The ordinary recurrence in proposals.path_value rescores it.
"""

from __future__ import annotations

import numpy as np
from numba.typed import List

from haplotype_reconstruction.core.kernels import kernel, ro_view, sigs

from .emissions import pair_index
from .overloads import overloads_for
from .parameters import (
    INTERVAL_SEED_STARTS,
    LOCAL_ITERATIONS,
    RELEVANCE_MARGIN,
    SEED_STARTS,
    SEEDED_SEARCH_MAX_SEEDS,
)


_F64_3_RO = sigs("f64[3]:ro")[0][0]
# Maximum total_bins (or unit bin count in wishes) that builds O(N B^2) background run tables.
# Above this threshold (e.g. coarse L2+ windows), exact O(N B Q) linear DP runs with 0 `runs` bytes.
_RUNS_MAX_BINS = 32


def _ro_f64_list(emissions):
    """Return a zero-copy typed ``List`` of read-only ``float64[:, :, :]`` views."""
    if isinstance(emissions, List):
        nb_type = getattr(emissions, "_numba_type_", None)
        if nb_type is not None and nb_type.item_type == _F64_3_RO:
            return emissions
    if len(emissions) == 0:
        return List.empty_list(_F64_3_RO)
    return List([ro_view(arr) for arr in emissions])


@kernel(overloads=overloads_for(__name__, "context"), cache=True, nogil=True)
def context(background_emissions, start, end, fz, bg, penalty):
    """Eliminate background runs for closed flanks. O(N B^2 Q). Returns runs, head, tail, full, focal_start,
    focal_end."""
    n, bins, nb = background_emissions.shape
    runs = np.full((n, bins, bins), -np.inf)
    head = np.full((n, bins), -np.inf)
    tail = np.full((n, bins), -np.inf)
    full = np.full(n, -np.inf)
    focal_start = np.empty((n, len(fz)))
    focal_end = np.empty((n, len(fz)))
    a_buf = np.empty(nb)
    b_buf = np.empty(nb)
    acc_buf = np.empty(nb)
    for s in range(n):
        top = -np.inf
        for z in range(start.shape[1]):
            v = start[s, z]
            if v > top:
                top = v
        fl = top - penalty
        for c in range(len(fz)):
            v = start[s, fz[c]]
            focal_start[s, c] = v if v > fl else fl
            focal_end[s, c] = end[s, fz[c]]
        if nb == 0 or bins == 0:
            continue
        for j in range(nb):
            v = start[s, bg[j]]
            a_buf[j] = v if v > fl else fl
            b_buf[j] = end[s, bg[j]]
        if bins == 1:
            r0 = -np.inf
            h0 = -np.inf
            t0 = -np.inf
            f0 = -np.inf
            for j in range(nb):
                e0 = background_emissions[s, 0, j]
                if e0 > r0:
                    r0 = e0
                ae = a_buf[j] + e0
                if ae > h0:
                    h0 = ae
                eb = e0 + b_buf[j]
                if eb > t0:
                    t0 = eb
                aeb = ae + b_buf[j]
                if aeb > f0:
                    f0 = aeb
            runs[s, 0, 0] = r0
            head[s, 0] = h0
            tail[s, 0] = t0
            full[s] = f0
            continue
        for i in range(bins):
            for j in range(nb):
                acc_buf[j] = 0.0
            if i == 0:
                for t in range(bins):
                    rm = -np.inf
                    hm = -np.inf
                    for j in range(nb):
                        val = acc_buf[j] + background_emissions[s, t, j]
                        acc_buf[j] = val
                        if val > rm:
                            rm = val
                        av = a_buf[j] + val
                        if av > hm:
                            hm = av
                    runs[s, 0, t] = rm
                    head[s, t] = hm
                tm = -np.inf
                fm = -np.inf
                for j in range(nb):
                    val = acc_buf[j]
                    vb = val + b_buf[j]
                    if vb > tm:
                        tm = vb
                    avb = a_buf[j] + vb
                    if avb > fm:
                        fm = avb
                tail[s, 0] = tm
                full[s] = fm
            else:
                for t in range(i, bins):
                    rm = -np.inf
                    for j in range(nb):
                        val = acc_buf[j] + background_emissions[s, t, j]
                        acc_buf[j] = val
                        if val > rm:
                            rm = val
                    runs[s, i, t] = rm
                tm = -np.inf
                for j in range(nb):
                    vb = acc_buf[j] + b_buf[j]
                    if vb > tm:
                        tm = vb
                tail[s, i] = tm
    return runs, head, tail, full, focal_start, focal_end


@kernel(overloads=overloads_for(__name__, "samples_value"), cache=True, nogil=True)
def samples_value(focal_emissions, unit, rows, begin, stop, ctx, penalty):
    """Per-sample path values on bins [begin, stop). O(N (B K+B^2))."""
    runs, head, tail, full, focal_start, focal_end = ctx
    n, k = focal_start.shape
    length = stop - begin
    out = np.empty(n)
    focal_values = np.empty(k)
    maxima = np.empty(length)
    for s in range(n):
        focal_values[:] = focal_start[s]
        top = -np.inf
        for c in range(k):
            top = max(top, focal_values[c])
        # A background start may exceed every focal start. Its first-bin
        # switch is already included in the closed focal_start and head arrays.
        for t in range(length):
            b = head[s, t]
            for i in range(1, t + 1):
                b = max(b, maxima[i - 1] - penalty + runs[s, i, t])
            row = rows[unit[begin + t]]
            ftop = -np.inf
            for c in range(k):
                focal_values[c] = max(focal_values[c], top - penalty) + focal_emissions[s, begin + t, row, c]
                ftop = max(ftop, focal_values[c])
            top = max(b, ftop)
            maxima[t] = top
        value = full[s]
        for i in range(1, length):
            value = max(value, maxima[i - 1] - penalty + tail[s, i])
        for c in range(k):
            value = max(value, focal_values[c] + focal_end[s, c])
        out[s] = value
    return out


@kernel(overloads=overloads_for(__name__, "value"), cache=True, nogil=True)
def value(focal_emissions, unit, rows, ctx, penalty):
    """Sum sample path values in sample order. O(N (B K+B^2))."""
    vals = samples_value(
        focal_emissions, unit, rows, np.int64(0), np.int64(focal_emissions.shape[1]), ctx, penalty
    )
    total = 0.0
    for s in range(len(vals)):
        total += vals[s]
    return total


@kernel(overloads=(), cache=True, nogil=True)
def _samples_value_linear(focal_emissions, background_emissions, unit, rows, begin, stop, start, end, fz, bg, penalty):
    """Exact linear-in-bins per-sample path values on ``[begin, stop)``. O(N (stop - begin) Q) time, O(Q) scratch."""
    n = start.shape[0]
    q = start.shape[1]
    k = len(fz)
    nb = len(bg)
    length = stop - begin
    out = np.empty(n)
    fv = np.empty(k)
    bv = np.empty(nb)
    for s in range(n):
        top = -np.inf
        for z in range(q):
            v = start[s, z]
            if v > top:
                top = v
        fl = top - penalty
        for c in range(k):
            v = start[s, fz[c]]
            fv[c] = v if v > fl else fl
        for j in range(nb):
            v = start[s, bg[j]]
            bv[j] = v if v > fl else fl
        if length > 0:
            row0 = rows[unit[begin]]
            top = -np.inf
            for c in range(k):
                v = fv[c] + focal_emissions[s, begin, row0, c]
                fv[c] = v
                if v > top:
                    top = v
            for j in range(nb):
                v = bv[j] + background_emissions[s, begin, j]
                bv[j] = v
                if v > top:
                    top = v
            for t in range(1, length):
                bn = begin + t
                fl = top - penalty
                row = rows[unit[bn]]
                top = -np.inf
                for c in range(k):
                    v = fv[c]
                    if fl > v:
                        v = fl
                    v += focal_emissions[s, bn, row, c]
                    fv[c] = v
                    if v > top:
                        top = v
                for j in range(nb):
                    v = bv[j]
                    if fl > v:
                        v = fl
                    v += background_emissions[s, bn, j]
                    bv[j] = v
                    if v > top:
                        top = v
        val = -np.inf
        for c in range(k):
            v = fv[c] + end[s, fz[c]]
            if v > val:
                val = v
        if length > 0:
            for j in range(nb):
                v = bv[j] + end[s, bg[j]]
                if v > val:
                    val = v
        out[s] = val
    return out


@kernel(overloads=(), cache=True, nogil=True)
def _value_linear(focal_emissions, background_emissions, unit, rows, start, end, fz, bg, penalty):
    """Exact linear-in-bins sum of sample path values in sample order. O(N B Q)."""
    vals = _samples_value_linear(
        focal_emissions, background_emissions, unit, rows, np.int64(0), np.int64(focal_emissions.shape[1]),
        start, end, fz, bg, penalty,
    )
    total = 0.0
    for s in range(len(vals)):
        total += vals[s]
    return total


@kernel(overloads=(), cache=True, nogil=True)
def _incumbent_fb_linear(
    s, focal_emissions, background_emissions, bins, rows, start, end, fz, bg, penalty,
    width, k, nb, F_f, F_b, F_top, G_f, G_b,
):
    """Fill unit-boundary forward states ``(F_f, F_b, F_top)`` and backward values ``(G_f, G_b)`` in O(B Q)."""
    q = start.shape[1]
    top = -np.inf
    for z in range(q):
        v = start[s, z]
        if v > top:
            top = v
    F_top[0] = top
    for c in range(k):
        F_f[0, c] = start[s, fz[c]]
    for j in range(nb):
        F_b[0, j] = start[s, bg[j]]
    cf = np.empty(k)
    cb = np.empty(nb)
    for c in range(k):
        cf[c] = F_f[0, c]
    for j in range(nb):
        cb[j] = F_b[0, j]
    for u in range(width):
        row = rows[u]
        for t in range(bins[u], bins[u + 1]):
            fl = top - penalty
            new_top = -np.inf
            for c in range(k):
                v = cf[c]
                if fl > v:
                    v = fl
                v += focal_emissions[s, t, row, c]
                cf[c] = v
                if v > new_top:
                    new_top = v
            for j in range(nb):
                v = cb[j]
                if fl > v:
                    v = fl
                v += background_emissions[s, t, j]
                cb[j] = v
                if v > new_top:
                    new_top = v
            top = new_top
        F_top[u + 1] = top
        for c in range(k):
            F_f[u + 1, c] = cf[c]
        for j in range(nb):
            F_b[u + 1, j] = cb[j]
    gf = np.empty(k)
    gb = np.empty(nb)
    for c in range(k):
        v = end[s, fz[c]]
        gf[c] = v
        G_f[width, c] = v
    for j in range(nb):
        v = end[s, bg[j]]
        gb[j] = v
        G_b[width, j] = v
    for u in range(width - 1, 0, -1):
        row = rows[u]
        for t in range(bins[u + 1] - 1, bins[u] - 1, -1):
            m = -np.inf
            for c in range(k):
                v = gf[c] + focal_emissions[s, t, row, c]
                gf[c] = v
                if v > m:
                    m = v
            for j in range(nb):
                v = gb[j] + background_emissions[s, t, j]
                gb[j] = v
                if v > m:
                    m = v
            sw = m - penalty
            for c in range(k):
                if sw > gf[c]:
                    gf[c] = sw
            for j in range(nb):
                if sw > gb[j]:
                    gb[j] = sw
        for c in range(k):
            G_f[u, c] = gf[c]
        for j in range(nb):
            G_b[u, j] = gb[j]


@kernel(overloads=(), cache=True, nogil=True, error_model="numpy")
def _single_sample_context(background_emissions, s, start, end, fz, bg, penalty, runs_s, head_s, tail_s, fs_s, fe_s):
    """Build single-sample background run tables in O(B^2 * nb) time and O(B^2) thread-local scratch (F036/F029)."""
    bins = background_emissions.shape[1]
    nb = len(bg)
    k = len(fz)
    q = start.shape[1]
    top = -np.inf
    for z in range(q):
        v = start[s, z]
        if v > top:
            top = v
    fl = top - penalty
    for c in range(k):
        v = start[s, fz[c]]
        fs_s[c] = v if v > fl else fl
        fe_s[c] = end[s, fz[c]]
    for i in range(bins):
        head_s[i] = -np.inf
        tail_s[i] = -np.inf
        for t in range(i, bins):
            runs_s[i, t] = -np.inf
    full_s = -np.inf
    if nb == 0 or bins == 0:
        return full_s
    a_buf = np.empty(nb)
    b_buf = np.empty(nb)
    acc_buf = np.empty(nb)
    for j in range(nb):
        v = start[s, bg[j]]
        a_buf[j] = v if v > fl else fl
        b_buf[j] = end[s, bg[j]]
    for i in range(bins):
        for j in range(nb):
            acc_buf[j] = 0.0
        if i == 0:
            for t in range(bins):
                rm = -np.inf
                hm = -np.inf
                for j in range(nb):
                    val = acc_buf[j] + background_emissions[s, t, j]
                    acc_buf[j] = val
                    if val > rm:
                        rm = val
                    av = a_buf[j] + val
                    if av > hm:
                        hm = av
                runs_s[0, t] = rm
                head_s[t] = hm
            tm = -np.inf
            fm = -np.inf
            for j in range(nb):
                val = acc_buf[j]
                vb = val + b_buf[j]
                if vb > tm:
                    tm = vb
                avb = a_buf[j] + vb
                if avb > fm:
                    fm = avb
            tail_s[0] = tm
            full_s = fm
        else:
            for t in range(i, bins):
                rm = -np.inf
                for j in range(nb):
                    val = acc_buf[j] + background_emissions[s, t, j]
                    acc_buf[j] = val
                    if val > rm:
                        rm = val
                runs_s[i, t] = rm
            tm = -np.inf
            for j in range(nb):
                vb = acc_buf[j] + b_buf[j]
                if vb > tm:
                    tm = vb
            tail_s[i] = tm
    return full_s


@kernel(overloads=(), cache=True, nogil=True, error_model="numpy")
def _incumbent_covector_1s(
    s,
    focal_emissions,
    bins,
    rows,
    runs_s,
    head_s,
    tail_s,
    full_s,
    fs_s,
    fe_s,
    penalty,
    width,
    total,
    k,
    focal_values,
    boundary,
    incumbent_maxima,
    beta,
    gamma,
    const,
    beta_work,
    gamma_work,
):
    """Single-sample incumbent covector using O(B^2) local ``runs_s`` (no N x B^2 allocation)."""
    top = -np.inf
    for c in range(k):
        v = fs_s[c]
        focal_values[c] = v
        boundary[0, c] = v
        if v > top:
            top = v
    first_top = top
    for u in range(width):
        row = rows[u]
        b_lo = bins[u]
        b_hi = bins[u + 1]
        for t in range(b_lo, b_hi):
            b = head_s[t]
            for i in range(1, t + 1):
                v = incumbent_maxima[i - 1] - penalty + runs_s[i, t]
                if v > b:
                    b = v
            fl = top - penalty
            ftop = -np.inf
            for c in range(k):
                fv = focal_values[c]
                if fl > fv:
                    fv = fl
                fv += focal_emissions[s, t, row, c]
                focal_values[c] = fv
                if fv > ftop:
                    ftop = fv
            top = b if b > ftop else ftop
            incumbent_maxima[t] = top
        for c in range(k):
            boundary[u + 1, c] = focal_values[c]
    for c in range(k):
        beta_work[c] = fe_s[c]
        beta[width, c] = fe_s[c]
    for j in range(total):
        gamma_work[j] = -np.inf
    for j in range(total - 1):
        gamma_work[j] = -penalty + tail_s[j + 1]
    suffix_constant = full_s
    for j in range(total):
        gamma[width, j] = gamma_work[j]
    const[width] = suffix_constant
    for u in range(width - 1, 0, -1):
        row = rows[u]
        b_lo = bins[u]
        b_hi = bins[u + 1]
        for t in range(b_hi - 1, b_lo - 1, -1):
            g = gamma_work[t]
            reach = -np.inf
            for c in range(k):
                bw = beta_work[c]
                if g > bw:
                    bw = g
                bw += focal_emissions[s, t, row, c]
                beta_work[c] = bw
                if bw > reach:
                    reach = bw
            for j in range(t):
                v = -penalty + runs_s[j + 1, t] + g
                if v > gamma_work[j]:
                    gamma_work[j] = v
            if t > 0:
                v = -penalty + reach
                if v > gamma_work[t - 1]:
                    gamma_work[t - 1] = v
            v_sc = head_s[t] + g
            if v_sc > suffix_constant:
                suffix_constant = v_sc
            gamma_work[t] = -np.inf
        for c in range(k):
            beta[u, c] = beta_work[c]
        for j in range(total):
            gamma[u, j] = gamma_work[j]
        const[u] = suffix_constant
    return first_top


@kernel(overloads=(), cache=True, nogil=True, error_model="numpy")
def _interval_scores_linear(
    focal_emissions, background_emissions, bins, seeds, incumbent, start, end, fz, bg, penalty,
):
    """Exact linear-in-bins equivalent of ``interval_scores`` with O(W Q) / O(B^2) per-sample scratch (zero N*B^2 ``runs``).

    When ``total_bins <= 96`` and ``2 * total_bins <= nb`` (e.g. B=33..96 at moderate/large K), builds
    a single-sample O(B^2) background table (<= 74 KB, independent of N) inside the sample loop so
    all seed restrictions score in O(B K + B^2) instead of O(B Q) (F036/F029). Larger spans stay strictly
    O(B Q) linear in bins.
    """
    n = start.shape[0]
    k = len(fz)
    nb = len(bg)
    width = len(incumbent)
    total = focal_emissions.shape[1]
    count = len(seeds)
    scores = np.zeros((count, width, width + 1))
    valid = np.zeros((count, width, width + 1), np.bool_)
    last_diff = np.full(count, -1, np.int64)
    for i in range(count):
        ld = -1
        for u in range(width):
            if seeds[i, u] != incumbent[u]:
                ld = u
        last_diff[i] = ld
        if ld < 0:
            continue
        for a in range(ld + 1):
            if seeds[i, a] == incumbent[a]:
                continue
            for c in range(a + 1, ld + 2):
                valid[i, a, c] = seeds[i, c - 1] != incumbent[c - 1]

    a_off = np.zeros(width + 1, np.int64)
    a_seeds = np.empty(count * width, np.int64)
    a_resume = np.empty(count * width, np.int64)
    a_max_stop = np.zeros(width, np.int64)
    sort_a = np.empty(count, np.int64)
    sort_b = np.empty(count, np.int64)
    pos = 0
    for a in range(width):
        n_act = 0
        max_stop = 0
        for i in range(count):
            if seeds[i, a] != incumbent[a]:
                sort_a[n_act] = i
                n_act += 1
                st = last_diff[i] + 1
                if st > max_stop:
                    max_stop = st
        if n_act > 1:
            src = _mergesort_row_indices(seeds, sort_a, sort_b, n_act, a, incumbent, np.bool_(False))
            for m in range(n_act):
                a_seeds[pos + m] = src[m]
        elif n_act == 1:
            a_seeds[pos] = sort_a[0]
        if n_act > 0:
            a_resume[pos] = a
            for m in range(1, n_act):
                prev_i = a_seeds[pos + m - 1]
                curr_i = a_seeds[pos + m]
                lim = last_diff[prev_i] + 1
                if last_diff[curr_i] + 1 < lim:
                    lim = last_diff[curr_i] + 1
                u_res = a
                while u_res < lim and seeds[prev_i, u_res] == seeds[curr_i, u_res]:
                    u_res += 1
                a_resume[pos + m] = u_res
        pos += n_act
        a_off[a + 1] = pos
        a_max_stop[a] = max_stop

    # Per-sample background elimination when total <= 96 and 2 * total <= nb (<= 74 KB per thread, O(1) in N).
    if total > 0 and total <= 96 and 2 * total <= nb and pos > 0:
        runs_s = np.empty((total, total))
        head_s = np.empty(total)
        tail_s = np.empty(total)
        fs_s = np.empty(k)
        fe_s = np.empty(k)
        boundary = np.empty((width + 1, k))
        incumbent_maxima = np.empty(total)
        bin_maxima = np.empty(total)
        base_b = np.empty(total)
        focal_values = np.empty(k)
        saved_focal = np.empty((width + 1, k))
        saved_score = np.empty(width + 1)
        beta = np.empty((width + 1, k))
        gamma = np.full((width + 1, total), -np.inf)
        const = np.empty(width + 1)
        prefix = np.empty((width + 1, width + 1))
        beta_work = np.empty(k)
        gamma_work = np.empty(total)
        for s in range(n):
            full_s = _single_sample_context(
                background_emissions, s, start, end, fz, bg, penalty, runs_s, head_s, tail_s, fs_s, fe_s
            )
            first_top = _incumbent_covector_1s(
                s,
                focal_emissions,
                bins,
                incumbent,
                runs_s,
                head_s,
                tail_s,
                full_s,
                fs_s,
                fe_s,
                penalty,
                width,
                total,
                k,
                focal_values,
                boundary,
                incumbent_maxima,
                beta,
                gamma,
                const,
                beta_work,
                gamma_work,
            )
            for c in range(1, width + 1):
                best = -np.inf
                for j in range(bins[0]):
                    v = incumbent_maxima[j] + gamma[c, j]
                    if v > best:
                        best = v
                prefix[0, c] = best
                for a in range(1, c):
                    for j in range(bins[a - 1], bins[a]):
                        v = incumbent_maxima[j] + gamma[c, j]
                        if v > best:
                            best = v
                    prefix[a, c] = best
            for a in range(width):
                p0 = a_off[a]
                p1 = a_off[a + 1]
                if p0 == p1:
                    continue
                split = bins[a]
                max_bin = bins[a_max_stop[a]]
                for t in range(split, max_bin):
                    b = head_s[t]
                    for j in range(1, split + 1):
                        v = incumbent_maxima[j - 1] - penalty + runs_s[j, t]
                        if v > b:
                            b = v
                    base_b[t] = b
                for c in range(k):
                    saved_focal[a, c] = boundary[a, c]
                for j in range(split):
                    bin_maxima[j] = incumbent_maxima[j]
                for m in range(p0, p1):
                    i = a_seeds[m]
                    u_res = a_resume[m]
                    stop_u = last_diff[i] + 1
                    for c2 in range(a + 1, u_res + 1):
                        if valid[i, a, c2]:
                            scores[i, a, c2] += saved_score[c2]
                    if u_res >= stop_u:
                        continue
                    for c in range(k):
                        focal_values[c] = saved_focal[u_res, c]
                    top = first_top if bins[u_res] == 0 else bin_maxima[bins[u_res] - 1]
                    for u in range(u_res, stop_u):
                        row = seeds[i, u]
                        b_lo = bins[u]
                        b_hi = bins[u + 1]
                        for t in range(b_lo, b_hi):
                            b = base_b[t]
                            for j in range(split + 1, t + 1):
                                v = bin_maxima[j - 1] - penalty + runs_s[j, t]
                                if v > b:
                                    b = v
                            ftop = -np.inf
                            fl = top - penalty
                            for c in range(k):
                                fv = focal_values[c]
                                if fl > fv:
                                    fv = fl
                                fv += focal_emissions[s, t, row, c]
                                focal_values[c] = fv
                                if fv > ftop:
                                    ftop = fv
                            top = b if b > ftop else ftop
                            bin_maxima[t] = top
                        c2 = u + 1
                        for c in range(k):
                            saved_focal[c2, c] = focal_values[c]
                        if not valid[i, a, c2]:
                            continue
                        value = const[c2] if const[c2] > prefix[a, c2] else prefix[a, c2]
                        for c in range(k):
                            v = focal_values[c] + beta[c2, c]
                            if v > value:
                                value = v
                        for j in range(split, b_hi):
                            v = bin_maxima[j] + gamma[c2, j]
                            if v > value:
                                value = v
                        saved_score[c2] = value
                        scores[i, a, c2] += value
        return scores, valid

    F_f = np.empty((width + 1, k))
    F_b = np.empty((width + 1, nb))
    F_top = np.empty(width + 1)
    G_f = np.empty((width + 1, k))
    G_b = np.empty((width + 1, nb))
    saved_f = np.empty((width + 1, k))
    saved_b = np.empty((width + 1, nb))
    saved_top = np.empty(width + 1)
    saved_score = np.empty(width + 1)
    cf = np.empty(k)
    cb = np.empty(nb)
    for s in range(n):
        _incumbent_fb_linear(
            s, focal_emissions, background_emissions, bins, incumbent, start, end, fz, bg, penalty,
            width, k, nb, F_f, F_b, F_top, G_f, G_b,
        )
        for a in range(width):
            p0 = a_off[a]
            p1 = a_off[a + 1]
            if p0 == p1:
                continue
            saved_top[a] = F_top[a]
            for c in range(k):
                saved_f[a, c] = F_f[a, c]
            for j in range(nb):
                saved_b[a, j] = F_b[a, j]
            for m in range(p0, p1):
                i = a_seeds[m]
                u_res = a_resume[m]
                stop_u = last_diff[i] + 1
                for c2 in range(a + 1, u_res + 1):
                    if valid[i, a, c2]:
                        scores[i, a, c2] += saved_score[c2]
                if u_res >= stop_u:
                    continue
                top = saved_top[u_res]
                for c in range(k):
                    cf[c] = saved_f[u_res, c]
                for j in range(nb):
                    cb[j] = saved_b[u_res, j]
                for u in range(u_res, stop_u):
                    row = seeds[i, u]
                    for t in range(bins[u], bins[u + 1]):
                        fl = top - penalty
                        new_top = -np.inf
                        for c in range(k):
                            v = cf[c]
                            if fl > v:
                                v = fl
                            v += focal_emissions[s, t, row, c]
                            cf[c] = v
                            if v > new_top:
                                new_top = v
                        for j in range(nb):
                            v = cb[j]
                            if fl > v:
                                v = fl
                            v += background_emissions[s, t, j]
                            cb[j] = v
                            if v > new_top:
                                new_top = v
                        top = new_top
                    c2 = u + 1
                    saved_top[c2] = top
                    for c in range(k):
                        saved_f[c2, c] = cf[c]
                    for j in range(nb):
                        saved_b[c2, j] = cb[j]
                    if not valid[i, a, c2]:
                        continue
                    val = -np.inf
                    for c in range(k):
                        v = cf[c] + G_f[c2, c]
                        if v > val:
                            val = v
                    for j in range(nb):
                        v = cb[j] + G_b[c2, j]
                        if v > val:
                            val = v
                    saved_score[c2] = val
                    scores[i, a, c2] += val
    return scores, valid


@kernel(overloads=(), cache=True, nogil=True, error_model="numpy")
def _unit_scores_linear(
    focal_emissions, background_emissions, bins, rows, cands, offsets, start, end, fz, bg, penalty, current,
):
    """Exact linear-in-bins equivalent of ``unit_scores`` with per-unit background elimination (F036/F029).

    For any unit with ``0 < b_u <= _RUNS_MAX_BINS`` and ``2 * b_u <= nb``, eliminates background states
    locally over ``[bu0, bu1)`` using an O(b_u^2) stack table (<= 8 KB, independent of N and total B),
    scoring all R candidates in O(R * (b_u K + b_u^2)) instead of O(R * b_u * Q).
    """
    n = start.shape[0]
    k = len(fz)
    nb = len(bg)
    width = len(rows)
    scores = np.zeros(len(cands))
    F_f = np.empty((width + 1, k))
    F_b = np.empty((width + 1, nb))
    F_top = np.empty(width + 1)
    G_f = np.empty((width + 1, k))
    G_b = np.empty((width + 1, nb))
    cf = np.empty(k)
    cb = np.empty(nb)
    entry_fv = np.empty(k)
    a_u = np.empty(nb)
    acc_u = np.empty(nb)
    runs_u = np.empty((_RUNS_MAX_BINS, _RUNS_MAX_BINS))
    head_u = np.empty(_RUNS_MAX_BINS)
    tail_u = np.empty(_RUNS_MAX_BINS)
    m_u = np.empty(_RUNS_MAX_BINS)
    for s in range(n):
        _incumbent_fb_linear(
            s, focal_emissions, background_emissions, bins, rows, start, end, fz, bg, penalty,
            width, k, nb, F_f, F_b, F_top, G_f, G_b,
        )
        for u in range(width):
            c2 = u + 1
            bu0 = bins[u]
            bu1 = bins[c2]
            b_u = bu1 - bu0
            ru_cur = rows[u]
            o0 = offsets[u]
            o1 = offsets[u + 1]
            if o1 <= o0:
                continue
            if b_u > 0 and b_u <= _RUNS_MAX_BINS and nb > 0 and 2 * b_u <= nb and (o1 - o0) > 2:
                fl0 = F_top[u] - penalty
                for c in range(k):
                    v = F_f[u, c]
                    entry_fv[c] = v if v > fl0 else fl0
                for j in range(nb):
                    v = F_b[u, j]
                    a_u[j] = v if v > fl0 else fl0
                full_u = -np.inf
                for ii in range(b_u):
                    for j in range(nb):
                        acc_u[j] = 0.0
                    if ii == 0:
                        for tt in range(b_u):
                            bn = bu0 + tt
                            rm = -np.inf
                            hm = -np.inf
                            for j in range(nb):
                                val = acc_u[j] + background_emissions[s, bn, j]
                                acc_u[j] = val
                                if val > rm:
                                    rm = val
                                av = a_u[j] + val
                                if av > hm:
                                    hm = av
                            runs_u[0, tt] = rm
                            head_u[tt] = hm
                        tm = -np.inf
                        fm = -np.inf
                        for j in range(nb):
                            vb = acc_u[j] + G_b[c2, j]
                            if vb > tm:
                                tm = vb
                            avb = a_u[j] + vb
                            if avb > fm:
                                fm = avb
                        tail_u[0] = tm
                        full_u = fm
                    else:
                        for tt in range(ii, b_u):
                            bn = bu0 + tt
                            rm = -np.inf
                            for j in range(nb):
                                val = acc_u[j] + background_emissions[s, bn, j]
                                acc_u[j] = val
                                if val > rm:
                                    rm = val
                            runs_u[ii, tt] = rm
                        tm = -np.inf
                        for j in range(nb):
                            vb = acc_u[j] + G_b[c2, j]
                            if vb > tm:
                                tm = vb
                        tail_u[ii] = tm
                if b_u == 1:
                    for i in range(o0, o1):
                        row = cands[i]
                        if row == ru_cur:
                            continue
                        val = full_u
                        for c in range(k):
                            v = entry_fv[c] + focal_emissions[s, bu0, row, c] + G_f[c2, c]
                            if v > val:
                                val = v
                        scores[i] += val
                else:
                    for i in range(o0, o1):
                        row = cands[i]
                        if row == ru_cur:
                            continue
                        ftop = -np.inf
                        for c in range(k):
                            fv = entry_fv[c] + focal_emissions[s, bu0, row, c]
                            cf[c] = fv
                            if fv > ftop:
                                ftop = fv
                        top = head_u[0] if head_u[0] > ftop else ftop
                        m_u[0] = top
                        for tt in range(1, b_u):
                            bn = bu0 + tt
                            b_bg = head_u[tt]
                            for ii in range(1, tt + 1):
                                v = m_u[ii - 1] - penalty + runs_u[ii, tt]
                                if v > b_bg:
                                    b_bg = v
                            fl = top - penalty
                            ftop = -np.inf
                            for c in range(k):
                                fv = cf[c]
                                if fl > fv:
                                    fv = fl
                                fv += focal_emissions[s, bn, row, c]
                                cf[c] = fv
                                if fv > ftop:
                                    ftop = fv
                            top = b_bg if b_bg > ftop else ftop
                            m_u[tt] = top
                        val = full_u
                        for ii in range(1, b_u):
                            v = m_u[ii - 1] - penalty + tail_u[ii]
                            if v > val:
                                val = v
                        for c in range(k):
                            v = cf[c] + G_f[c2, c]
                            if v > val:
                                val = v
                        scores[i] += val
                continue
            for i in range(o0, o1):
                row = cands[i]
                if row == ru_cur:
                    continue
                top = F_top[u]
                for c in range(k):
                    cf[c] = F_f[u, c]
                for j in range(nb):
                    cb[j] = F_b[u, j]
                for t in range(bu0, bu1):
                    fl = top - penalty
                    new_top = -np.inf
                    for c in range(k):
                        v = cf[c]
                        if fl > v:
                            v = fl
                        v += focal_emissions[s, t, row, c]
                        cf[c] = v
                        if v > new_top:
                            new_top = v
                    for j in range(nb):
                        v = cb[j]
                        if fl > v:
                            v = fl
                        v += background_emissions[s, t, j]
                        cb[j] = v
                        if v > new_top:
                            new_top = v
                    top = new_top
                val = -np.inf
                for c in range(k):
                    v = cf[c] + G_f[c2, c]
                    if v > val:
                        val = v
                for j in range(nb):
                    v = cb[j] + G_b[c2, j]
                    if v > val:
                        val = v
                scores[i] += val
    for u in range(width):
        for i in range(offsets[u], offsets[u + 1]):
            if cands[i] == rows[u]:
                scores[i] = current
    return scores


@kernel(overloads=overloads_for(__name__, "advance"), cache=True, nogil=True)
def advance(focal_emissions, background_emissions, rows, start, begin, stop, fz, bg, penalty):
    """Forward message for one row per sample on a bin interval. O(N B Q)."""
    current = start.copy()
    out = np.empty_like(start)
    for t in range(begin, stop):
        for s in range(start.shape[0]):
            top = -np.inf
            for z in range(start.shape[1]):
                top = max(top, current[s, z])
            floor = top - penalty
            for c in range(len(fz)):
                z = fz[c]
                out[s, z] = max(current[s, z], floor) + focal_emissions[s, t, rows[s], c]
            for j in range(len(bg)):
                z = bg[j]
                out[s, z] = max(current[s, z], floor) + background_emissions[s, t, j]
        current[:] = out
    return current


@kernel(overloads=overloads_for(__name__, "latent"), cache=True, nogil=True)
def latent(focal_emissions, background_emissions, unit, rows, fz, bg, penalty, start, end):
    """Trace the optimal bin states for sample-specific unit rows. O(N B Q). Stay wins transition ties, then the
    first pair state.

    Returns (chosen, order): order[s] = 0 when sample s's trace took no exactly tied maximum at a step it uses (the
    final state, or the switch source at a bin where the traced state switched): the trace is then decided by values
    alone; 1 when it did, but every optimal trace (every resolution of every tie) gives the same verdict, per unit,
    on whether the sample's path uses a focal state there (the only thing wishes reads from the trace): the
    pair-state order, hence the founder labelling, cannot change wishes; 2 otherwise (order-sensitive). The set of
    optimal traces is followed backwards from the tied final states through stays and every tied switch source,
    O(B Q) per tied sample."""
    n, q = start.shape
    bins = focal_emissions.shape[1]
    chosen = np.empty((n, bins), np.int64)
    previous = np.empty((bins, q), np.int64)
    arg_tied = np.zeros(bins, np.bool_)
    ismax = np.zeros((bins, q), np.bool_)
    order = np.zeros(n, np.int64)
    state_values = np.empty(q)
    out = np.empty(q)
    has = np.zeros(q, np.bool_)
    for c in range(len(fz)):
        has[fz[c]] = True
    reach = np.zeros(q, np.bool_)
    nxt = np.zeros(q, np.bool_)
    bgset = np.zeros(q, np.bool_)
    bgnxt = np.zeros(q, np.bool_)
    for s in range(n):
        state_values[:] = start[s]
        for t in range(bins):
            arg = 0
            tie = False
            for z in range(1, q):
                if state_values[z] > state_values[arg]:
                    arg = z
                    tie = False
                elif state_values[z] == state_values[arg]:
                    tie = True
            arg_tied[t] = tie
            if tie:
                top = state_values[arg]
                for z in range(q):
                    ismax[t, z] = state_values[z] == top
            floor = state_values[arg] - penalty
            for z in range(q):
                previous[t, z] = z if state_values[z] >= floor else arg
            for c in range(len(fz)):
                z = fz[c]
                out[z] = max(state_values[z], floor) + focal_emissions[s, t, rows[s, unit[t]], c]
            for j in range(len(bg)):
                z = bg[j]
                out[z] = max(state_values[z], floor) + background_emissions[s, t, j]
            state_values[:] = out
        zbest = 0
        flag = False
        for z in range(1, q):
            if state_values[z] + end[s, z] > state_values[zbest] + end[s, zbest]:
                zbest = z
                flag = False
            elif state_values[z] + end[s, z] == state_values[zbest] + end[s, zbest]:
                flag = True
        best = state_values[zbest] + end[s, zbest]
        for t in range(bins - 1, -1, -1):
            chosen[s, t] = zbest
            source = previous[t, zbest]
            if source != zbest and arg_tied[t]:
                flag = True
            zbest = source
        if not flag:
            continue
        order[s] = 1
        # Every optimal trace: reach = the states at bin tt on some optimal trace; per unit, positive = some trace
        # uses a focal state in it, bgset = states on a trace that stays in background states through the unit
        # from its last bin down to bin tt.
        for z in range(q):
            reach[z] = state_values[z] + end[s, z] == best
        t = bins - 1
        while t >= 0 and order[s] == 1:
            u = unit[t]
            b0 = t
            while b0 > 0 and unit[b0 - 1] == u:
                b0 -= 1
            positive = False
            negative = False
            for z in range(q):
                bgset[z] = reach[z] and not has[z]
            tt = t
            while True:
                for z in range(q):
                    if reach[z] and has[z]:
                        positive = True
                if tt == b0:
                    for z in range(q):
                        if bgset[z]:
                            negative = True
                if tt == 0:
                    break
                switch_reach = False
                switch_bg = False
                for z in range(q):
                    nxt[z] = False
                    bgnxt[z] = False
                for z in range(q):
                    if reach[z]:
                        if previous[tt, z] == z:
                            nxt[z] = True
                        else:
                            switch_reach = True
                    if tt > b0 and bgset[z]:
                        if previous[tt, z] == z:
                            bgnxt[z] = True
                        else:
                            switch_bg = True
                if switch_reach or switch_bg:
                    if arg_tied[tt]:
                        for a in range(q):
                            if ismax[tt, a]:
                                if switch_reach:
                                    nxt[a] = True
                                if switch_bg and not has[a]:
                                    bgnxt[a] = True
                    else:
                        # The untied switch source: previous[tt, z] of any switching state.
                        a = -1
                        for z in range(q):
                            if previous[tt, z] != z:
                                a = previous[tt, z]
                                break
                        if switch_reach:
                            nxt[a] = True
                        if switch_bg and not has[a]:
                            bgnxt[a] = True
                for z in range(q):
                    reach[z] = nxt[z]
                    bgset[z] = bgnxt[z]
                tt -= 1
                if tt < b0:
                    break
            if positive and negative:
                order[s] = 2
            t = b0 - 1
    return chosen, order


@kernel(overloads=overloads_for(__name__, "wishes"), cache=True, nogil=True)
def wishes(
    focal_emissions, background_emissions, unit, bins, cands, offsets, incumbent, fz, bg, penalty, start, end, upper
):
    """Jointly choose each sample's whole-unit rows and hidden path. O(N (B^2 Q+R B K+R B^2)). Units unused by its
    focal path retain the incumbent. Returns (paths, order): the largest of the samples' latent order codes (0 no
    used tie, 1 ties that cannot change wishes, 2 order-sensitive)."""
    n = start.shape[0]
    w = len(incumbent)
    paths = np.empty((n, w), np.int64)
    prefix = start.copy()
    for u in range(w):
        bu = bins[u + 1] - bins[u]
        scores = np.empty((offsets[u + 1] - offsets[u], n))
        trial = incumbent.copy()
        if bu > _RUNS_MAX_BINS:
            for i in range(offsets[u], offsets[u + 1]):
                trial[u] = cands[i]
                scores[i - offsets[u]] = _samples_value_linear(
                    focal_emissions, background_emissions, unit, trial, bins[u], bins[u + 1],
                    prefix, upper[u + 1], fz, bg, penalty,
                )
        else:
            ctx = context(background_emissions[:, bins[u] : bins[u + 1]], prefix, upper[u + 1], fz, bg, penalty)
            for i in range(offsets[u], offsets[u + 1]):
                trial[u] = cands[i]
                scores[i - offsets[u]] = samples_value(
                    focal_emissions, unit, trial, bins[u], bins[u + 1], ctx, penalty
                )
        for s in range(n):
            best = 0
            for i in range(offsets[u], offsets[u + 1]):
                if cands[i] == incumbent[u]:
                    best = i - offsets[u]
            for i in range(offsets[u], offsets[u + 1]):
                j = i - offsets[u]
                if scores[j, s] > scores[best, s]:
                    best = j
            paths[s, u] = cands[offsets[u] + best]
        prefix = advance(
            focal_emissions, background_emissions, paths[:, u], prefix, bins[u], bins[u + 1], fz, bg, penalty
        )
    chosen, order = latent(focal_emissions, background_emissions, unit, paths, fz, bg, penalty, start, end)
    has = np.zeros(start.shape[1], np.bool_)
    for c in range(len(fz)):
        has[fz[c]] = True
    for s in range(n):
        for u in range(w):
            uses = False
            for t in range(bins[u], bins[u + 1]):
                uses = uses or has[chosen[s, t]]
            if not uses:
                paths[s, u] = incumbent[u]
    return paths, (order.max() if len(order) > 0 else np.int64(0))


@kernel(overloads=overloads_for(__name__, "before"), cache=True, nogil=True)
def before(a, b, incumbent, reverse):
    """Incumbent-first lexicographic content order, reversed when requested. O(W)."""
    for u in range(len(a)):
        if a[u] == b[u]:
            continue
        if a[u] == incumbent[u]:
            return True
        if b[u] == incumbent[u]:
            return False
        return a[u] > b[u] if reverse else a[u] < b[u]
    return False


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _row_before_from(paths, ia, ib, start_u, incumbent, reverse):
    """Incumbent-first lexicographic comparison of ``paths[ia]`` and ``paths[ib]`` on units ``[start_u, W)``."""
    w = paths.shape[1]
    for u in range(start_u, w):
        va = paths[ia, u]
        vb = paths[ib, u]
        if va == vb:
            continue
        inc = incumbent[u]
        if va == inc:
            return True
        if vb == inc:
            return False
        return va > vb if reverse else va < vb
    return False


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _mergesort_row_indices(paths, src, dst, n_items, start_u, incumbent, reverse):
    """Stable bottom-up mergesort of ``src[:n_items]`` using ``_row_before_from``; returns sorted slice."""
    a_buf = src[:n_items]
    b_buf = dst[:n_items]
    run = 1
    while run < n_items:
        left = 0
        while left < n_items:
            mid = left + run
            if mid > n_items:
                mid = n_items
            right = mid + run
            if right > n_items:
                right = n_items
            li = left
            ri = mid
            wi = left
            while li < mid and ri < right:
                if _row_before_from(paths, a_buf[ri], a_buf[li], start_u, incumbent, reverse):
                    b_buf[wi] = a_buf[ri]
                    ri += 1
                else:
                    b_buf[wi] = a_buf[li]
                    li += 1
                wi += 1
            while li < mid:
                b_buf[wi] = a_buf[li]
                li += 1
                wi += 1
            while ri < right:
                b_buf[wi] = a_buf[ri]
                ri += 1
                wi += 1
            left = right
        tmp = a_buf
        a_buf = b_buf
        b_buf = tmp
        run <<= 1
    return a_buf


@kernel(overloads=(), cache=True, nogil=True)
def _incumbent_covector(
    s,
    focal_emissions,
    unit,
    bins,
    rows,
    runs,
    head,
    tail,
    full,
    focal_start,
    focal_end,
    penalty,
    width,
    total,
    k,
    focal_values,
    boundary,
    incumbent_maxima,
    beta,
    gamma,
    const,
    beta_work,
    gamma_work,
):
    """Forward states and backward suffix covectors of ``rows`` for sample ``s``; returns ``first_top``."""
    focal_values[:] = focal_start[s]
    top = -np.inf
    for c in range(k):
        v = focal_values[c]
        if v > top:
            top = v
    first_top = top
    boundary[0] = focal_values
    for t in range(total):
        b = head[s, t]
        for i in range(1, t + 1):
            v = incumbent_maxima[i - 1] - penalty + runs[s, i, t]
            if v > b:
                b = v
        row = rows[unit[t]]
        fl = top - penalty
        ftop = -np.inf
        for c in range(k):
            fv = focal_values[c]
            if fl > fv:
                fv = fl
            fv += focal_emissions[s, t, row, c]
            focal_values[c] = fv
            if fv > ftop:
                ftop = fv
        top = b if b > ftop else ftop
        incumbent_maxima[t] = top
        if t + 1 == bins[unit[t] + 1]:
            boundary[unit[t] + 1] = focal_values
    beta_work[:] = focal_end[s]
    gamma_work[:] = -np.inf
    for j in range(total - 1):
        gamma_work[j] = -penalty + tail[s, j + 1]
    suffix_constant = full[s]
    beta[width] = beta_work
    gamma[width] = gamma_work
    const[width] = suffix_constant
    for t in range(total - 1, bins[1] - 1, -1):
        g = gamma_work[t]
        row = rows[unit[t]]
        reach = -np.inf
        for c in range(k):
            bw = beta_work[c]
            if g > bw:
                bw = g
            bw += focal_emissions[s, t, row, c]
            beta_work[c] = bw
            if bw > reach:
                reach = bw
        for j in range(t):
            v = -penalty + runs[s, j + 1, t] + g
            if v > gamma_work[j]:
                gamma_work[j] = v
        if t > 0:
            v = -penalty + reach
            if v > gamma_work[t - 1]:
                gamma_work[t - 1] = v
        v_sc = head[s, t] + g
        if v_sc > suffix_constant:
            suffix_constant = v_sc
        gamma_work[t] = -np.inf
        if t == bins[unit[t]]:
            u = unit[t]
            beta[u] = beta_work
            gamma[u] = gamma_work
            const[u] = suffix_constant
    return first_top


@kernel(overloads=overloads_for(__name__, "unique"), cache=True, nogil=True)
def unique(paths, count, incumbent, reverse):
    """Deduplicate paths in O(P W) via open-addressing hash and sort unique rows in O(U W log U)."""
    width = paths.shape[1]
    if count <= 0:
        return np.empty((0, width), np.int64)
    if count == 1:
        out1 = np.empty((1, width), np.int64)
        for u in range(width):
            out1[0, u] = paths[0, u]
        return out1
    cap = 4
    target = 2 * count
    while cap < target:
        cap <<= 1
    mask = np.uint64(cap - 1)
    slots = np.full(cap, -1, np.int64)
    uniq = np.empty(count, np.int64)
    u_count = 0
    for i in range(count):
        h = np.uint64(0x9E3779B97F4A7C15)
        for u in range(width):
            x = np.uint64(paths[i, u]) + np.uint64(0x9E3779B97F4A7C15)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = (h ^ x) * np.uint64(0x9E3779B97F4A7C15)
            h ^= h >> np.uint64(31)
        slot = np.int64(h & mask)
        found = False
        while True:
            existing = slots[slot]
            if existing == -1:
                break
            same = True
            for u in range(width):
                if paths[existing, u] != paths[i, u]:
                    same = False
                    break
            if same:
                found = True
                break
            slot = (slot + 1) & (cap - 1)
        if not found:
            slots[slot] = i
            uniq[u_count] = i
            u_count += 1
    if u_count > 1:
        dst = np.empty(u_count, np.int64)
        uniq = _mergesort_row_indices(paths, uniq, dst, u_count, np.int64(0), incumbent, np.bool_(reverse))
    out = np.empty((u_count, width), np.int64)
    for k in range(u_count):
        idx = uniq[k]
        for u in range(width):
            out[k, u] = paths[idx, u]
    return out


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _row_hash(row):
    """SplitMix64 row hash matching ``unique``."""
    h = np.uint64(0x9E3779B97F4A7C15)
    for u in range(len(row)):
        x = np.uint64(row[u]) + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h = (h ^ x) * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(31)
    return h


@kernel(overloads=(), cache=True, nogil=True)
def _cap_seeds(seeds, wish, incumbent, max_seeds):
    """Cap ``before``-sorted unique ``seeds`` to ``max_seeds``: incumbent + top ``(-carrier_count, before)``.

    Sample-order-independent and deterministic in ``O((|seeds| + |wish|) W)`` time; preserves ascending
    ``before`` order of the retained seeds and returns ``seeds`` unchanged when ``len(seeds) <= max_seeds``.
    ``incumbent`` is guaranteed retention only when it is already a row of ``seeds``; an absent ``incumbent``
    is not inserted (callers must prepend it before deduplicating with ``unique``).
    """
    u_count = len(seeds)
    width = seeds.shape[1]
    if u_count <= max_seeds:
        return seeds
    if max_seeds <= 0:
        return np.empty((0, width), np.int64)
    n_wish = len(wish)
    cap = 4
    target = 2 * u_count
    while cap < target:
        cap <<= 1
    mask = np.uint64(cap - 1)
    slots = np.full(cap, -1, np.int64)
    for i in range(u_count):
        slot = np.int64(_row_hash(seeds[i]) & mask)
        while slots[slot] != -1:
            slot = (slot + 1) & (cap - 1)
        slots[slot] = i
    counts = np.zeros(u_count, np.int64)
    for s in range(n_wish):
        slot = np.int64(_row_hash(wish[s]) & mask)
        while True:
            existing = slots[slot]
            if existing == -1:
                break
            same = True
            for u in range(width):
                if seeds[existing, u] != wish[s, u]:
                    same = False
                    break
            if same:
                counts[existing] += 1
                break
            slot = (slot + 1) & (cap - 1)
    # Guarantee incumbent is retained even when no sample wished for it.
    slot = np.int64(_row_hash(incumbent) & mask)
    while True:
        existing = slots[slot]
        if existing == -1:
            break
        same = True
        for u in range(width):
            if seeds[existing, u] != incumbent[u]:
                same = False
                break
        if same:
            counts[existing] = n_wish + 1
            break
        slot = (slot + 1) & (cap - 1)
    hist = np.zeros(n_wish + 2, np.int64)
    for i in range(u_count):
        hist[counts[i]] += 1
    rem = max_seeds
    cutoff = np.int64(0)
    for c in range(n_wish + 1, -1, -1):
        h_c = hist[c]
        if h_c >= rem:
            cutoff = np.int64(c)
            break
        rem -= h_c
    out = np.empty((max_seeds, width), np.int64)
    pos = 0
    for i in range(u_count):
        cnt = counts[i]
        if cnt > cutoff or (cnt == cutoff and rem > 0):
            if cnt == cutoff:
                rem -= 1
            for u in range(width):
                out[pos, u] = seeds[i, u]
            pos += 1
    return out


@kernel(overloads=overloads_for(__name__, "best_starts"), cache=True, nogil=True)
def best_starts(paths, scores, count, incumbent, reverse, tol):
    """Select six distinct whole wishes; score ties within tol use before. O(SEED_STARTS P W)."""
    taken = np.zeros(len(paths), np.bool_)
    out = np.empty((min(count, len(paths)), paths.shape[1]), np.int64)
    for j in range(len(out)):
        top = -np.inf
        for i in range(len(paths)):
            if not taken[i]:
                top = max(top, scores[i])
        best = -1
        for i in range(len(paths)):
            if taken[i] or scores[i] < top - tol:
                continue
            if best < 0 or before(paths[i], paths[best], incumbent, np.bool_(reverse)):
                best = i
        taken[best] = True
        out[j] = paths[best]
    return out


@kernel(overloads=overloads_for(__name__, "interval_scores"), cache=True, nogil=True)
def interval_scores(focal_emissions, unit, bins, seeds, incumbent, ctx, penalty):
    """Score every valid seed restriction [a,c), with changed endpoints. Shares prefix DP states
    across proposals via lexicographic trie order, stops at each seed's last_diff, and precomputes
    incumbent-prefix background maxima per starting unit. Whole paths use (0,W)."""
    runs, head, tail, full, focal_start, focal_end = ctx
    n, k = focal_start.shape
    width = len(incumbent)
    total = focal_emissions.shape[1]
    count = len(seeds)
    scores = np.zeros((count, width, width + 1))
    valid = np.zeros((count, width, width + 1), np.bool_)
    last_diff = np.full(count, -1, np.int64)
    for i in range(count):
        ld = -1
        for u in range(width):
            if seeds[i, u] != incumbent[u]:
                ld = u
        last_diff[i] = ld
        if ld < 0:
            continue
        for a in range(ld + 1):
            if seeds[i, a] == incumbent[a]:
                continue
            for c in range(a + 1, ld + 2):
                valid[i, a, c] = seeds[i, c - 1] != incumbent[c - 1]

    # Build per-starting-unit sorted active seed schedules and shared-prefix resume depths once.
    a_off = np.zeros(width + 1, np.int64)
    a_seeds = np.empty(count * width, np.int64)
    a_resume = np.empty(count * width, np.int64)
    a_max_stop = np.zeros(width, np.int64)
    sort_a = np.empty(count, np.int64)
    sort_b = np.empty(count, np.int64)
    pos = 0
    for a in range(width):
        n_act = 0
        max_stop = 0
        for i in range(count):
            if seeds[i, a] != incumbent[a]:
                sort_a[n_act] = i
                n_act += 1
                st = last_diff[i] + 1
                if st > max_stop:
                    max_stop = st
        if n_act > 1:
            src = _mergesort_row_indices(seeds, sort_a, sort_b, n_act, a, incumbent, np.bool_(False))
            for m in range(n_act):
                a_seeds[pos + m] = src[m]
        elif n_act == 1:
            a_seeds[pos] = sort_a[0]
        if n_act > 0:
            a_resume[pos] = a
            for m in range(1, n_act):
                prev_i = a_seeds[pos + m - 1]
                curr_i = a_seeds[pos + m]
                lim = last_diff[prev_i] + 1
                if last_diff[curr_i] + 1 < lim:
                    lim = last_diff[curr_i] + 1
                u_res = a
                while u_res < lim and seeds[prev_i, u_res] == seeds[curr_i, u_res]:
                    u_res += 1
                a_resume[pos + m] = u_res
        pos += n_act
        a_off[a + 1] = pos
        a_max_stop[a] = max_stop

    boundary = np.empty((width + 1, k))
    incumbent_maxima = np.empty(total)
    bin_maxima = np.empty(total)
    base_b = np.empty(total)
    focal_values = np.empty(k)
    saved_focal = np.empty((width + 1, k))
    saved_score = np.empty(width + 1)
    beta = np.empty((width + 1, k))
    gamma = np.full((width + 1, total), -np.inf)
    const = np.empty(width + 1)
    prefix = np.empty((width + 1, width + 1))
    beta_work = np.empty(k)
    gamma_work = np.empty(total)
    for s in range(n):
        first_top = _incumbent_covector(
            s,
            focal_emissions,
            unit,
            bins,
            incumbent,
            runs,
            head,
            tail,
            full,
            focal_start,
            focal_end,
            penalty,
            width,
            total,
            k,
            focal_values,
            boundary,
            incumbent_maxima,
            beta,
            gamma,
            const,
            beta_work,
            gamma_work,
        )
        # Incremental O(W B) computation of prefix[a, c] = max_{j < bins[a]} (incumbent_maxima[j] + gamma[c, j]).
        for c in range(1, width + 1):
            best = -np.inf
            for j in range(bins[0]):
                v = incumbent_maxima[j] + gamma[c, j]
                if v > best:
                    best = v
            prefix[0, c] = best
            for a in range(1, c):
                for j in range(bins[a - 1], bins[a]):
                    v = incumbent_maxima[j] + gamma[c, j]
                    if v > best:
                        best = v
                prefix[a, c] = best
        for a in range(width):
            p0 = a_off[a]
            p1 = a_off[a + 1]
            if p0 == p1:
                continue
            split = bins[a]
            max_bin = bins[a_max_stop[a]]
            for t in range(split, max_bin):
                b = head[s, t]
                for j in range(1, split + 1):
                    v = incumbent_maxima[j - 1] - penalty + runs[s, j, t]
                    if v > b:
                        b = v
                base_b[t] = b
            for c in range(k):
                saved_focal[a, c] = boundary[a, c]
            for j in range(split):
                bin_maxima[j] = incumbent_maxima[j]
            for m in range(p0, p1):
                i = a_seeds[m]
                u_res = a_resume[m]
                stop_u = last_diff[i] + 1
                for c2 in range(a + 1, u_res + 1):
                    if valid[i, a, c2]:
                        scores[i, a, c2] += saved_score[c2]
                if u_res >= stop_u:
                    continue
                for c in range(k):
                    focal_values[c] = saved_focal[u_res, c]
                top = first_top if bins[u_res] == 0 else bin_maxima[bins[u_res] - 1]
                for u in range(u_res, stop_u):
                    row = seeds[i, u]
                    b_lo = bins[u]
                    b_hi = bins[u + 1]
                    for t in range(b_lo, b_hi):
                        b = base_b[t]
                        for j in range(split + 1, t + 1):
                            v = bin_maxima[j - 1] - penalty + runs[s, j, t]
                            if v > b:
                                b = v
                        ftop = -np.inf
                        fl = top - penalty
                        for c in range(k):
                            fv = focal_values[c]
                            if fl > fv:
                                fv = fl
                            fv += focal_emissions[s, t, row, c]
                            focal_values[c] = fv
                            if fv > ftop:
                                ftop = fv
                        top = b if b > ftop else ftop
                        bin_maxima[t] = top
                    c2 = u + 1
                    for c in range(k):
                        saved_focal[c2, c] = focal_values[c]
                    if not valid[i, a, c2]:
                        continue
                    value = const[c2] if const[c2] > prefix[a, c2] else prefix[a, c2]
                    for c in range(k):
                        v = focal_values[c] + beta[c2, c]
                        if v > value:
                            value = v
                    for j in range(split, b_hi):
                        v = bin_maxima[j] + gamma[c2, j]
                        if v > value:
                            value = v
                    saved_score[c2] = value
                    scores[i, a, c2] += value
    return scores, valid


@kernel(overloads=overloads_for(__name__, "best_intervals"), cache=True, nogil=True)
def best_intervals(seeds, scores, valid, count, incumbent, reverse, tol):
    """Select six distinct restrictions, excluding whole seeds; ties use before. O(INTERVAL_SEED_STARTS P W^3)."""
    total, width = seeds.shape
    first_diff = np.full(total, width, np.int64)
    last_diff = np.full(total, -1, np.int64)
    for i in range(total):
        for u in range(width):
            if seeds[i, u] != incumbent[u]:
                if first_diff[i] == width:
                    first_diff[i] = u
                last_diff[i] = u
    taken = np.zeros((total, width, width + 1), np.bool_)
    out = np.empty((count, width), np.int64)
    found = 0
    trial = np.empty(width, np.int64)
    best = np.empty(width, np.int64)
    while found < count:
        top = -np.inf
        for i in range(total):
            for a in range(width):
                for c in range(a + 1, width + 1):
                    if valid[i, a, c] and not taken[i, a, c] and not (a <= first_diff[i] and c > last_diff[i]):
                        top = max(top, scores[i, a, c])
        if top == -np.inf:
            break
        chosen = False
        for i in range(total):
            for a in range(width):
                for c in range(a + 1, width + 1):
                    if (
                        not valid[i, a, c]
                        or taken[i, a, c]
                        or (a <= first_diff[i] and c > last_diff[i])
                        or scores[i, a, c] < top - tol
                    ):
                        continue
                    trial[:] = incumbent
                    trial[a:c] = seeds[i, a:c]
                    if not chosen or before(trial, best, incumbent, np.bool_(reverse)):
                        best[:] = trial
                        chosen = True
        out[found] = best
        found += 1
        # A valid interval (i, a, c) requires seeds[i, a] != incumbent[a] and seeds[i, c-1] != incumbent[c-1],
        # so any interval matching `best` must have exact endpoints (best_a, best_c) where best differs from incumbent.
        best_a = width
        best_c = -1
        for u in range(width):
            if best[u] != incumbent[u]:
                if best_a == width:
                    best_a = u
                best_c = u + 1
        if best_c > best_a:
            for i in range(total):
                if not valid[i, best_a, best_c] or taken[i, best_a, best_c]:
                    continue
                same = True
                for u in range(best_a, best_c):
                    if seeds[i, u] != best[u]:
                        same = False
                        break
                if same:
                    taken[i, best_a, best_c] = True
    return out[:found].copy()


@kernel(overloads=overloads_for(__name__, "unit_scores"), cache=True, nogil=True)
def unit_scores(focal_emissions, unit, bins, rows, cands, offsets, ctx, penalty, current):
    """Score every single-unit move using shared incumbent messages. O(N (B K+B^2+W B+R (B K+B^2))). Current rows
    use current."""
    runs, head, tail, full, focal_start, focal_end = ctx
    n, k = focal_start.shape
    width = len(rows)
    total = focal_emissions.shape[1]
    scores = np.zeros(len(cands))
    boundary = np.empty((width + 1, k))
    incumbent_maxima = np.empty(total)
    bin_maxima = np.empty(total)
    focal_values = np.empty(k)
    entry_fv = np.empty(k)
    base_b = np.empty(total)
    beta = np.empty((width + 1, k))
    gamma = np.full((width + 1, total), -np.inf)
    const = np.empty(width + 1)
    beta_work = np.empty(k)
    gamma_work = np.empty(total)
    for s in range(n):
        first_top = _incumbent_covector(
            s,
            focal_emissions,
            unit,
            bins,
            rows,
            runs,
            head,
            tail,
            full,
            focal_start,
            focal_end,
            penalty,
            width,
            total,
            k,
            focal_values,
            boundary,
            incumbent_maxima,
            beta,
            gamma,
            const,
            beta_work,
            gamma_work,
        )
        for u in range(width):
            c2 = u + 1
            bu0 = bins[u]
            bu1 = bins[c2]
            floor = const[c2]
            for j in range(bu0):
                im = incumbent_maxima[j]
                bin_maxima[j] = im
                v = im + gamma[c2, j]
                if v > floor:
                    floor = v
            entry = first_top if u == 0 else incumbent_maxima[bu0 - 1]
            # Hoist candidate-independent prefix background maxima base_b[t] and entry floor entry_fv[c].
            for t in range(bu0, bu1):
                b = head[s, t]
                for j in range(1, bu0 + 1):
                    v = incumbent_maxima[j - 1] - penalty + runs[s, j, t]
                    if v > b:
                        b = v
                base_b[t] = b
            fl0 = entry - penalty
            for c in range(k):
                bv = boundary[u, c]
                entry_fv[c] = bv if bv > fl0 else fl0
            ru_cur = rows[u]
            if bu1 - bu0 == 1:
                t0 = bu0
                b0 = base_b[t0]
                g0 = gamma[c2, t0]
                for i in range(offsets[u], offsets[u + 1]):
                    row = cands[i]
                    if row == ru_cur:
                        continue
                    ftop = -np.inf
                    value = floor
                    for c in range(k):
                        fv = entry_fv[c] + focal_emissions[s, t0, row, c]
                        if fv > ftop:
                            ftop = fv
                        v = fv + beta[c2, c]
                        if v > value:
                            value = v
                    top = b0 if b0 > ftop else ftop
                    vg = top + g0
                    if vg > value:
                        value = vg
                    scores[i] += value
            else:
                for i in range(offsets[u], offsets[u + 1]):
                    row = cands[i]
                    if row == ru_cur:
                        continue
                    # First bin t = bu0 uses hoisted entry_fv and base_b[bu0].
                    b = base_b[bu0]
                    ftop = -np.inf
                    for c in range(k):
                        fv = entry_fv[c] + focal_emissions[s, bu0, row, c]
                        focal_values[c] = fv
                        if fv > ftop:
                            ftop = fv
                    top = b if b > ftop else ftop
                    bin_maxima[bu0] = top
                    for t in range(bu0 + 1, bu1):
                        b = base_b[t]
                        for j in range(bu0 + 1, t + 1):
                            v = bin_maxima[j - 1] - penalty + runs[s, j, t]
                            if v > b:
                                b = v
                        fl = top - penalty
                        ftop = -np.inf
                        for c in range(k):
                            fv = focal_values[c]
                            if fl > fv:
                                fv = fl
                            fv += focal_emissions[s, t, row, c]
                            focal_values[c] = fv
                            if fv > ftop:
                                ftop = fv
                        top = b if b > ftop else ftop
                        bin_maxima[t] = top
                    value = floor
                    for c in range(k):
                        v = focal_values[c] + beta[c2, c]
                        if v > value:
                            value = v
                    for j in range(bu0, bu1):
                        v = bin_maxima[j] + gamma[c2, j]
                        if v > value:
                            value = v
                    scores[i] += value
    for u in range(width):
        for i in range(offsets[u], offsets[u + 1]):
            if cands[i] == rows[u]:
                scores[i] = current
    return scores


@kernel(overloads=overloads_for(__name__, "ascend"), cache=True, nogil=True)
def ascend(focal_emissions, unit, bins, cands, offsets, seed, incumbent, ctx, penalty, tol, reverse):
    """Best improving single-unit ascent with exact rechecks. O(I (N (B K+B^2+W B+R (B K+B^2))+C W)). Returns rows,
    value, evaluations, steps, capped."""
    rows = seed.copy()
    h = value(focal_emissions, unit, rows, ctx, penalty)
    evaluations = 1
    for iteration in range(LOCAL_ITERATIONS):
        scores = unit_scores(focal_emissions, unit, bins, rows, cands, offsets, ctx, penalty, h)
        evaluations += len(cands) - len(rows)
        best = h
        for i in range(len(cands)):
            best = max(best, scores[i])
        if best <= h + tol:
            return rows, h, evaluations, iteration + 1, False
        # The first complete path within tol of the best improving value, independent of the enumeration order.
        chosen = rows.copy()
        selected = False
        trial = rows.copy()
        for u in range(len(rows)):
            for i in range(offsets[u], offsets[u + 1]):
                r = cands[i]
                if r == rows[u]:
                    continue
                candidate_value = scores[i]
                if candidate_value >= best - tol and candidate_value > h + tol:
                    trial[:] = rows
                    trial[u] = r
                    if not selected or before(trial, chosen, incumbent, np.bool_(reverse)):
                        chosen[:] = trial
                        selected = True
        hn = value(focal_emissions, unit, chosen, ctx, penalty)
        evaluations += 1
        if hn <= h + tol:
            return rows, h, evaluations, iteration + 1, False
        rows[:] = chosen
        h = hn
    return rows, h, evaluations, LOCAL_ITERATIONS, True


@kernel(
    overloads="f64[4], f64[3], i64[1]*7, f64, f64[2], f64[2], f64[3], f64, b, i64[1]",
    cache=True, nogil=True,
)
def _search_core(
    focal_emissions,
    background_emissions,
    unit,
    bins,
    cands,
    offsets,
    incumbent,
    fz,
    bg,
    penalty,
    start,
    end,
    upper,
    tol,
    reverse,
    stats,
):
    """Run wishes, interval restrictions, and bounded ascent on already-filtered relevant samples."""
    width = len(incumbent)
    total_bins = focal_emissions.shape[1]
    use_linear = total_bins > _RUNS_MAX_BINS
    if use_linear:
        ctx = (
            np.empty((0, 0, 0)),
            np.empty((0, 0)),
            np.empty((0, 0)),
            np.empty(0),
            np.empty((0, 0)),
            np.empty((0, 0)),
        )
        initial = _value_linear(focal_emissions, background_emissions, unit, incumbent, start, end, fz, bg, penalty)
    else:
        ctx = context(background_emissions, start, end, fz, bg, penalty)
        initial = value(focal_emissions, unit, incumbent, ctx, penalty)
    stats[0] += 1
    wish, order = wishes(
        focal_emissions, background_emissions, unit, bins, cands, offsets, incumbent, fz, bg, penalty, start, end, upper
    )
    stats[7] = order
    raw = np.empty((len(wish) + 1, width), np.int64)
    raw[0] = incumbent
    raw[1:] = wish
    seeds = unique(raw, len(raw), incumbent, np.bool_(reverse))
    if len(seeds) > SEEDED_SEARCH_MAX_SEEDS:
        seeds = _cap_seeds(seeds, wish, incumbent, np.int64(SEEDED_SEARCH_MAX_SEEDS))
    stats[2] = len(seeds)
    if use_linear:
        scores, valid = _interval_scores_linear(
            focal_emissions, background_emissions, bins, seeds, incumbent, start, end, fz, bg, penalty
        )
    else:
        scores, valid = interval_scores(focal_emissions, unit, bins, seeds, incumbent, ctx, penalty)
    whole_scores = np.empty(len(seeds))
    for i in range(len(seeds)):
        # A seed equal to the incumbent at its first or last unit is one of its own restrictions; score it there.
        whole_scores[i] = initial
        a = 0
        while a < width and seeds[i, a] == incumbent[a]:
            a += 1
        c = width
        while c > a and seeds[i, c - 1] == incumbent[c - 1]:
            c -= 1
        if c > a:
            whole_scores[i] = scores[i, a, c]
        for x in range(width):
            for y in range(x + 1, width + 1):
                stats[3] += int(valid[i, x, y])
    stats[0] += stats[3]
    whole = best_starts(seeds, whole_scores, np.int64(SEED_STARTS), incumbent, np.bool_(reverse), tol)
    intervals = best_intervals(seeds, scores, valid, np.int64(INTERVAL_SEED_STARTS), incumbent, np.bool_(reverse), tol)
    raw = np.empty((1 + len(whole) + len(intervals), width), np.int64)
    raw[0] = incumbent
    raw[1 : 1 + len(whole)] = whole
    raw[1 + len(whole) :] = intervals
    starts = unique(raw, len(raw), incumbent, np.bool_(reverse))
    stats[4] = len(starts)
    finishes = np.empty_like(starts)
    finish_values = np.empty(len(starts))
    top = initial
    # 1-step memo table shared across starts in this focal solve: skips redundant unit_scores sweeps
    # whenever two starts converge onto the same state while preserving exact stats and endpoints.
    max_memo = len(starts) * LOCAL_ITERATIONS + 1
    memo_rows = np.empty((max_memo, width), np.int64)
    memo_next = np.empty((max_memo, width), np.int64)
    memo_val = np.empty(max_memo, np.float64)
    memo_imp = np.zeros(max_memo, np.bool_)
    memo_hash = np.empty(max_memo, np.uint64)
    memo_count = 0
    cand_evals = len(cands) - width
    trial = np.empty(width, np.int64)
    chosen_step = np.empty(width, np.int64)
    for i in range(len(starts)):
        rows = starts[i].copy()
        if use_linear:
            h = _value_linear(focal_emissions, background_emissions, unit, rows, start, end, fz, bg, penalty)
        else:
            h = value(focal_emissions, unit, rows, ctx, penalty)
        evaluations = 1
        steps_used = LOCAL_ITERATIONS
        capped = True
        for iteration in range(LOCAL_ITERATIONS):
            hv = np.uint64(14695981039346656037)
            for u in range(width):
                hv = (hv ^ np.uint64(rows[u] + 1)) * np.uint64(1099511628211)
            hit = -1
            for m_i in range(memo_count):
                if memo_hash[m_i] == hv:
                    same = True
                    for u in range(width):
                        if memo_rows[m_i, u] != rows[u]:
                            same = False
                            break
                    if same:
                        hit = m_i
                        break
            if hit >= 0:
                evaluations += cand_evals
                if not memo_imp[hit]:
                    steps_used = iteration + 1
                    capped = False
                    break
                evaluations += 1
                rows[:] = memo_next[hit]
                h = memo_val[hit]
                continue
            if use_linear:
                sc = _unit_scores_linear(
                    focal_emissions, background_emissions, bins, rows, cands, offsets, start, end, fz, bg, penalty, h
                )
            else:
                sc = unit_scores(focal_emissions, unit, bins, rows, cands, offsets, ctx, penalty, h)
            evaluations += cand_evals
            best_s = h
            for j in range(len(cands)):
                if sc[j] > best_s:
                    best_s = sc[j]
            improved = False
            hn = h
            if best_s > h + tol:
                selected_step = False
                for u in range(width):
                    for j in range(offsets[u], offsets[u + 1]):
                        r = cands[j]
                        if r == rows[u]:
                            continue
                        cv = sc[j]
                        if cv >= best_s - tol and cv > h + tol:
                            trial[:] = rows
                            trial[u] = r
                            if not selected_step or before(trial, chosen_step, incumbent, np.bool_(reverse)):
                                chosen_step[:] = trial
                                selected_step = True
                if use_linear:
                    hn = _value_linear(
                        focal_emissions, background_emissions, unit, chosen_step, start, end, fz, bg, penalty
                    )
                else:
                    hn = value(focal_emissions, unit, chosen_step, ctx, penalty)
                evaluations += 1
                if hn > h + tol:
                    improved = True
            if memo_count < max_memo:
                memo_rows[memo_count] = rows
                memo_hash[memo_count] = hv
                memo_imp[memo_count] = improved
                if improved:
                    memo_next[memo_count] = chosen_step
                    memo_val[memo_count] = hn
                memo_count += 1
            if not improved:
                steps_used = iteration + 1
                capped = False
                break
            rows[:] = chosen_step
            h = hn
        finishes[i] = rows
        finish_values[i] = h
        stats[0] += evaluations
        stats[5] += steps_used
        stats[6] += int(capped)
        if h > top:
            top = h
    best = incumbent.copy()
    best_value = initial
    if initial < top - tol:
        selected = False
        for i in range(len(finishes)):
            h = finish_values[i]
            if h >= top - tol and h > initial + tol:
                if not selected or before(finishes[i], best, incumbent, np.bool_(reverse)):
                    best[:] = finishes[i]
                    best_value = h
                    selected = True
    return best, best_value - initial, stats


# Byte cap on per-call gathered emission/context buffers (fe + be + runs + head/tail + start/end/upper)
# inside search_emissions. Calls above this cap reuse a single bounded sample chunk across lockstep sweeps
# with exact equivalence (avoiding 2-16+ GiB spikes at large R / total_bins).
_SEARCH_EMISSIONS_BUDGET_BYTES = 256 << 20


@kernel(overloads=(), cache=True, nogil=True)
def _gather_sample_chunk(
    emissions,
    index,
    c0,
    cl,
    bins,
    cands,
    offsets,
    bg_pair,
    focal_pair,
    nb,
    k,
    start,
    end,
    upper,
    want_upper,
    fe_c,
    be_c,
    start_c,
    end_c,
    upper_c,
    gather_background,
):
    """Gather relevant samples ``index[c0 : c0 + cl]`` into preallocated contiguous chunk buffers."""
    w = len(emissions)
    u_len = upper.shape[0]
    if gather_background:
        for i in range(cl):
            s = index[c0 + i]
            start_c[i] = start[s]
            end_c[i] = end[s]
            if want_upper:
                for u in range(u_len):
                    upper_c[u, i] = upper[u, s]
    for u in range(w):
        e = emissions[u]
        bu = e.shape[2]
        b0 = bins[u]
        o0 = offsets[u]
        rows_u = offsets[u + 1] - o0
        for i in range(cl):
            s = index[c0 + i]
            for t in range(bu):
                bn = b0 + t
                if gather_background:
                    for j in range(nb):
                        be_c[i, bn, j] = e[s, bg_pair[u, j], t]
                for ri in range(rows_u):
                    row = cands[o0 + ri]
                    for c in range(k):
                        fe_c[i, bn, row, c] = e[s, focal_pair[u, ri, c], t]


@kernel(overloads=(), cache=True, inline="never", nogil=True)
def _chunk_initial_value(fe_c, be_c, unit, incumbent, start_c, end_c, fz, bg, penalty):
    """Evaluate one chunk's incumbent value in its own scope so ``ctx`` releases before ``wishes``."""
    ctx = context(be_c, start_c, end_c, fz, bg, penalty)
    return value(fe_c, unit, incumbent, ctx, penalty)


@kernel(overloads=(), cache=True, nogil=True)
def _search_emissions_chunked(
    emissions,
    index,
    m,
    cs,
    total_bins,
    rmax,
    unit,
    bins,
    cands,
    offsets,
    incumbent,
    fz,
    bg,
    bg_pair,
    focal_pair,
    penalty,
    start,
    end,
    upper,
    tol,
    reverse,
    stats,
    keep_context=False,
):
    """Sample-chunked exact equivalent of ``_search_core`` reusing one ``(cs, ...)`` emission buffer.

    Every phase (initial value, wishes, interval_scores, start values, and lockstep ascent iterations)
    accumulates linearly over contiguous chunks ``index[c0 : c0 + cl]`` so peak ``fe + be + runs`` RAM
    stays bounded by ``_SEARCH_EMISSIONS_BUDGET_BYTES`` while preserving exact tie breaks, memoization,
    and ``stats`` counters.
    """
    width = len(incumbent)
    k = len(fz)
    nb = len(bg)
    q = start.shape[1]
    u_len = upper.shape[0]
    fe_buf = np.empty((cs, total_bins, rmax, k))
    be_buf = np.empty((cs, total_bins, nb))
    start_buf = np.empty((cs, q))
    end_buf = np.empty((cs, q))
    upper_full = np.empty((u_len, cs, q))
    empty_upper = np.empty((0, 0, 0), np.float64)

    # Background runs and boundary terms are independent of the candidate row.
    # Keep one compact tuple per chunk when their joint size was reserved.
    use_linear = total_bins > _RUNS_MAX_BINS
    if use_linear:
        keep_context = False
    cached_contexts = []
    # Pass 1: incumbent value and per-sample wishes.
    initial = 0.0
    wish = np.empty((m, width), np.int64)
    order = np.int64(0)
    upper_c = empty_upper
    for c0 in range(0, m, cs):
        cl = m - c0 if c0 + cs > m else cs
        fe_c = fe_buf[:cl]
        be_c = be_buf[:cl]
        start_c = start_buf[:cl]
        end_c = end_buf[:cl]
        if cl == cs:
            upper_c = upper_full
        else:
            upper_full = empty_upper
            upper_c = empty_upper
            upper_c = np.empty((u_len, cl, q))
        _gather_sample_chunk(
            emissions,
            index,
            c0,
            cl,
            bins,
            cands,
            offsets,
            bg_pair,
            focal_pair,
            nb,
            k,
            start,
            end,
            upper,
            np.bool_(True),
            fe_c,
            be_c,
            start_c,
            end_c,
            upper_c,
            np.bool_(True),
        )
        if use_linear:
            initial += _value_linear(fe_c, be_c, unit, incumbent, start_c, end_c, fz, bg, penalty)
        elif keep_context:
            cached_contexts.append(context(be_c, start_c, end_c, fz, bg, penalty))
            initial += value(fe_c, unit, incumbent, cached_contexts[-1], penalty)
        else:
            initial += _chunk_initial_value(fe_c, be_c, unit, incumbent, start_c, end_c, fz, bg, penalty)
        w_c, ord_c = wishes(fe_c, be_c, unit, bins, cands, offsets, incumbent, fz, bg, penalty, start_c, end_c, upper_c)
        wish[c0 : c0 + cl] = w_c
        if ord_c > order:
            order = ord_c
    upper_full = empty_upper
    upper_c = empty_upper
    stats[0] += 1
    stats[7] = order

    raw = np.empty((len(wish) + 1, width), np.int64)
    raw[0] = incumbent
    raw[1:] = wish
    seeds = unique(raw, len(raw), incumbent, np.bool_(reverse))
    if len(seeds) > SEEDED_SEARCH_MAX_SEEDS:
        seeds = _cap_seeds(seeds, wish, incumbent, np.int64(SEEDED_SEARCH_MAX_SEEDS))
    stats[2] = len(seeds)

    # Pass 2: interval_scores summed across chunks (valid depends only on seeds and incumbent).
    scores = np.zeros((len(seeds), width, width + 1), np.float64)
    valid = np.zeros((len(seeds), width, width + 1), np.bool_)
    for c0 in range(0, m, cs):
        cl = m - c0 if c0 + cs > m else cs
        fe_c = fe_buf[:cl]
        be_c = be_buf[:cl]
        start_c = start_buf[:cl]
        end_c = end_buf[:cl]
        _gather_sample_chunk(
            emissions,
            index,
            c0,
            cl,
            bins,
            cands,
            offsets,
            bg_pair,
            focal_pair,
            nb,
            k,
            start,
            end,
            upper,
            np.bool_(False),
            fe_c,
            be_c,
            start_c,
            end_c,
            empty_upper,
            np.bool_(not keep_context),
        )
        if use_linear:
            sc_c, valid = _interval_scores_linear(fe_c, be_c, bins, seeds, incumbent, start_c, end_c, fz, bg, penalty)
        else:
            ctx = cached_contexts[c0 // cs] if keep_context else context(be_c, start_c, end_c, fz, bg, penalty)
            sc_c, valid = interval_scores(fe_c, unit, bins, seeds, incumbent, ctx, penalty)
        scores += sc_c

    whole_scores = np.empty(len(seeds))
    for i in range(len(seeds)):
        whole_scores[i] = initial
        a = 0
        while a < width and seeds[i, a] == incumbent[a]:
            a += 1
        c = width
        while c > a and seeds[i, c - 1] == incumbent[c - 1]:
            c -= 1
        if c > a:
            whole_scores[i] = scores[i, a, c]
        for x in range(width):
            for y in range(x + 1, width + 1):
                stats[3] += int(valid[i, x, y])
    stats[0] += stats[3]
    whole = best_starts(seeds, whole_scores, np.int64(SEED_STARTS), incumbent, np.bool_(reverse), tol)
    intervals = best_intervals(seeds, scores, valid, np.int64(INTERVAL_SEED_STARTS), incumbent, np.bool_(reverse), tol)
    raw = np.empty((1 + len(whole) + len(intervals), width), np.int64)
    raw[0] = incumbent
    raw[1 : 1 + len(whole)] = whole
    raw[1 + len(whole) :] = intervals
    starts = unique(raw, len(raw), incumbent, np.bool_(reverse))
    n_starts = len(starts)
    stats[4] = n_starts

    # Pass 3: initial value of every unique start in one chunk sweep.
    cur_rows = starts.copy()
    cur_h = np.zeros(n_starts, np.float64)
    for c0 in range(0, m, cs):
        cl = m - c0 if c0 + cs > m else cs
        fe_c = fe_buf[:cl]
        be_c = be_buf[:cl]
        start_c = start_buf[:cl]
        end_c = end_buf[:cl]
        _gather_sample_chunk(
            emissions,
            index,
            c0,
            cl,
            bins,
            cands,
            offsets,
            bg_pair,
            focal_pair,
            nb,
            k,
            start,
            end,
            upper,
            np.bool_(False),
            fe_c,
            be_c,
            start_c,
            end_c,
            empty_upper,
            np.bool_(not keep_context),
        )
        if use_linear:
            for i in range(n_starts):
                cur_h[i] += _value_linear(fe_c, be_c, unit, cur_rows[i], start_c, end_c, fz, bg, penalty)
        else:
            ctx = cached_contexts[c0 // cs] if keep_context else context(be_c, start_c, end_c, fz, bg, penalty)
            for i in range(n_starts):
                cur_h[i] += value(fe_c, unit, cur_rows[i], ctx, penalty)

    # Lockstep single-unit ascent across active starts, sharing one chunk gather + context per iteration.
    max_memo = n_starts * LOCAL_ITERATIONS + 1
    memo_rows = np.empty((max_memo, width), np.int64)
    memo_next = np.empty((max_memo, width), np.int64)
    memo_val = np.empty(max_memo, np.float64)
    memo_imp = np.zeros(max_memo, np.bool_)
    memo_hash = np.empty(max_memo, np.uint64)
    memo_count = 0
    cand_evals = len(cands) - width
    trial = np.empty(width, np.int64)
    active = np.ones(n_starts, np.bool_)
    evals = np.ones(n_starts, np.int64)
    steps_used = np.full(n_starts, LOCAL_ITERATIONS, np.int64)
    capped = np.ones(n_starts, np.bool_)
    need_rows = np.empty((n_starts, width), np.int64)
    need_hash = np.empty(n_starts, np.uint64)
    need_h = np.empty(n_starts, np.float64)
    need_slot = np.full(n_starts, -1, np.int64)
    cand_step = np.empty((n_starts, width), np.int64)

    for iteration in range(LOCAL_ITERATIONS):
        n_need = 0
        any_active = False
        for i in range(n_starts):
            need_slot[i] = -1
            if not active[i]:
                continue
            any_active = True
            hv = np.uint64(14695981039346656037)
            for u in range(width):
                hv = (hv ^ np.uint64(cur_rows[i, u] + 1)) * np.uint64(1099511628211)
            hit = -1
            for m_i in range(memo_count):
                if memo_hash[m_i] == hv:
                    same = True
                    for u in range(width):
                        if memo_rows[m_i, u] != cur_rows[i, u]:
                            same = False
                            break
                    if same:
                        hit = m_i
                        break
            if hit >= 0:
                evals[i] += cand_evals
                if not memo_imp[hit]:
                    steps_used[i] = iteration + 1
                    capped[i] = False
                    active[i] = False
                else:
                    evals[i] += 1
                    cur_rows[i] = memo_next[hit]
                    cur_h[i] = memo_val[hit]
                continue
            dup = -1
            for ni in range(n_need):
                if need_hash[ni] == hv:
                    same = True
                    for u in range(width):
                        if need_rows[ni, u] != cur_rows[i, u]:
                            same = False
                            break
                    if same:
                        dup = ni
                        break
            if dup >= 0:
                need_slot[i] = dup
            else:
                need_rows[n_need] = cur_rows[i]
                need_hash[n_need] = hv
                need_h[n_need] = cur_h[i]
                need_slot[i] = n_need
                n_need += 1
        if not any_active:
            break
        if n_need > 0:
            sc_need = np.zeros((n_need, len(cands)), np.float64)
            for c0 in range(0, m, cs):
                cl = m - c0 if c0 + cs > m else cs
                fe_c = fe_buf[:cl]
                be_c = be_buf[:cl]
                start_c = start_buf[:cl]
                end_c = end_buf[:cl]
                _gather_sample_chunk(
                    emissions,
                    index,
                    c0,
                    cl,
                    bins,
                    cands,
                    offsets,
                    bg_pair,
                    focal_pair,
                    nb,
                    k,
                    start,
                    end,
                    upper,
                    np.bool_(False),
                    fe_c,
                    be_c,
                    start_c,
                    end_c,
                    empty_upper,
                    np.bool_(not keep_context),
                )
                if use_linear:
                    for ni in range(n_need):
                        sc_part = _unit_scores_linear(
                            fe_c, be_c, bins, need_rows[ni], cands, offsets, start_c, end_c, fz, bg, penalty, 0.0
                        )
                        for j in range(len(cands)):
                            sc_need[ni, j] += sc_part[j]
                else:
                    ctx = cached_contexts[c0 // cs] if keep_context else context(be_c, start_c, end_c, fz, bg, penalty)
                    for ni in range(n_need):
                        sc_part = unit_scores(fe_c, unit, bins, need_rows[ni], cands, offsets, ctx, penalty, 0.0)
                        for j in range(len(cands)):
                            sc_need[ni, j] += sc_part[j]
            need_check = np.zeros(n_need, np.bool_)
            need_imp = np.zeros(n_need, np.bool_)
            cand_h = np.zeros(n_need, np.float64)
            any_check = False
            for ni in range(n_need):
                h = need_h[ni]
                for u in range(width):
                    ru = need_rows[ni, u]
                    for j in range(offsets[u], offsets[u + 1]):
                        if cands[j] == ru:
                            sc_need[ni, j] = h
                best_s = h
                for j in range(len(cands)):
                    if sc_need[ni, j] > best_s:
                        best_s = sc_need[ni, j]
                if best_s > h + tol:
                    selected_step = False
                    for u in range(width):
                        for j in range(offsets[u], offsets[u + 1]):
                            r = cands[j]
                            if r == need_rows[ni, u]:
                                continue
                            cv = sc_need[ni, j]
                            if cv >= best_s - tol and cv > h + tol:
                                trial[:] = need_rows[ni]
                                trial[u] = r
                                if not selected_step or before(trial, cand_step[ni], incumbent, np.bool_(reverse)):
                                    cand_step[ni] = trial
                                    selected_step = True
                    need_check[ni] = True
                    any_check = True
            if any_check:
                for c0 in range(0, m, cs):
                    cl = m - c0 if c0 + cs > m else cs
                    fe_c = fe_buf[:cl]
                    be_c = be_buf[:cl]
                    start_c = start_buf[:cl]
                    end_c = end_buf[:cl]
                    _gather_sample_chunk(
                        emissions,
                        index,
                        c0,
                        cl,
                        bins,
                        cands,
                        offsets,
                        bg_pair,
                        focal_pair,
                        nb,
                        k,
                        start,
                        end,
                        upper,
                        np.bool_(False),
                        fe_c,
                        be_c,
                        start_c,
                        end_c,
                        empty_upper,
                        np.bool_(not keep_context),
                    )
                    if use_linear:
                        for ni in range(n_need):
                            if need_check[ni]:
                                cand_h[ni] += _value_linear(
                                    fe_c, be_c, unit, cand_step[ni], start_c, end_c, fz, bg, penalty
                                )
                    else:
                        ctx = cached_contexts[c0 // cs] if keep_context else context(be_c, start_c, end_c, fz, bg, penalty)
                        for ni in range(n_need):
                            if need_check[ni]:
                                cand_h[ni] += value(fe_c, unit, cand_step[ni], ctx, penalty)
                for ni in range(n_need):
                    if need_check[ni] and cand_h[ni] > need_h[ni] + tol:
                        need_imp[ni] = True
            for ni in range(n_need):
                if memo_count < max_memo:
                    memo_rows[memo_count] = need_rows[ni]
                    memo_hash[memo_count] = need_hash[ni]
                    memo_imp[memo_count] = need_imp[ni]
                    if need_imp[ni]:
                        memo_next[memo_count] = cand_step[ni]
                        memo_val[memo_count] = cand_h[ni]
                    memo_count += 1
            seen_ni = np.zeros(n_need, np.bool_)
            for i in range(n_starts):
                ni = need_slot[i]
                if ni < 0:
                    continue
                evals[i] += cand_evals
                if not seen_ni[ni]:
                    seen_ni[ni] = True
                    if need_check[ni]:
                        evals[i] += 1
                elif need_imp[ni]:
                    evals[i] += 1
                if not need_imp[ni]:
                    steps_used[i] = iteration + 1
                    capped[i] = False
                    active[i] = False
                else:
                    cur_rows[i] = cand_step[ni]
                    cur_h[i] = cand_h[ni]

    top = initial
    for i in range(n_starts):
        stats[0] += evals[i]
        stats[5] += steps_used[i]
        stats[6] += int(capped[i])
        if cur_h[i] > top:
            top = cur_h[i]
    best = incumbent.copy()
    best_value = initial
    if initial < top - tol:
        selected = False
        for i in range(n_starts):
            h = cur_h[i]
            if h >= top - tol and h > initial + tol:
                if not selected or before(cur_rows[i], best, incumbent, np.bool_(reverse)):
                    best[:] = cur_rows[i]
                    best_value = h
                    selected = True
    return best, best_value - initial, stats


@kernel(
    overloads=(
        "list(f64[3]:ro), i64[2], i64[1]*2, i64, i64[1]*5, "
        "f64, f64[2]*2, f64[3], f64, b, i64"
    ),
    cache=True,
    nogil=True,
)
def _search_emissions_kernel(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    fz,
    bg,
    penalty,
    start,
    end,
    upper,
    tol,
    reverse,
    budget_bytes,
):
    """Internal search_emissions with configurable sample-chunk byte budget (for unit testing)."""
    stats = np.zeros(8, np.int64)
    n, q = start.shape
    w = len(emissions)
    k = len(fz)
    nb = len(bg)
    bins = np.zeros(w + 1, np.int64)
    rmax = 0
    max_rows_u = 1
    for u in range(w):
        bins[u + 1] = bins[u] + emissions[u].shape[2]
        rows_u = offsets[u + 1] - offsets[u]
        if rows_u > max_rows_u:
            max_rows_u = rows_u
        rmax = max(rmax, rows_u)
    for i in range(len(cands)):
        if cands[i] + 1 > rmax:
            rmax = cands[i] + 1
    for u in range(w):
        if incumbent[u] + 1 > rmax:
            rmax = incumbent[u] + 1
    total_bins = bins[w]

    # Step 1: Identify relevant samples without allocating (N, B, R, K) or (N, B, nb).
    keep = np.zeros(n, np.bool_)
    if nb == 0:
        keep[:] = True
    else:
        bg_vals = np.empty((n, nb))
        bg_pair_u = np.empty(nb, np.int64)
        first_bin = True
        for u in range(w):
            e = emissions[u]
            bu = e.shape[2]
            if bu == 0:
                continue
            for j in range(nb):
                z = bg[j]
                bg_pair_u[j] = pair_index(cols[u, first[z]], cols[u, second[z]])
            for s in range(n):
                t0 = 0
                if first_bin:
                    top = -np.inf
                    for z in range(q):
                        if start[s, z] > top:
                            top = start[s, z]
                    fl0 = top - penalty
                    for j in range(nb):
                        v = start[s, bg[j]]
                        if fl0 > v:
                            v = fl0
                        bg_vals[s, j] = v + e[s, bg_pair_u[j], 0]
                    t0 = 1
                for t in range(t0, bu):
                    btop = -np.inf
                    for j in range(nb):
                        if bg_vals[s, j] > btop:
                            btop = bg_vals[s, j]
                    fl = btop - penalty
                    for j in range(nb):
                        v = bg_vals[s, j]
                        if fl > v:
                            v = fl
                        bg_vals[s, j] = v + e[s, bg_pair_u[j], t]
            first_bin = False
        upper0 = upper[0]
        for s in range(n):
            best_bg = -np.inf
            for j in range(nb):
                v = bg_vals[s, j] + end[s, bg[j]]
                if v > best_bg:
                    best_bg = v
            relaxed = -np.inf
            for z in range(q):
                v = start[s, z] + upper0[s, z]
                if v > relaxed:
                    relaxed = v
            keep[s] = relaxed > best_bg + RELEVANCE_MARGIN * max(1.0, abs(best_bg))

    index = np.flatnonzero(keep)
    m = len(index)
    stats[1] = m
    if m == 0:
        return incumbent.copy(), 0.0, stats

    unit = np.empty(total_bins, np.int64)
    bg_pair = np.empty((w, nb), np.int64)
    focal_pair = np.empty((w, max_rows_u, k), np.int64)
    for u in range(w):
        bu = emissions[u].shape[2]
        b0 = bins[u]
        for t in range(bu):
            unit[b0 + t] = u
        for j in range(nb):
            z = bg[j]
            bg_pair[u, j] = pair_index(cols[u, first[z]], cols[u, second[z]])
        o0 = offsets[u]
        rows_u = offsets[u + 1] - o0
        for ri in range(rows_u):
            row = cands[o0 + ri]
            for c in range(k):
                other = row if c == focal else cols[u, c]
                focal_pair[u, ri, c] = pair_index(row, other)

    u_len = upper.shape[0]
    # Small-bin windows cache O(B^2) background run tables; large-bin windows (total_bins > _RUNS_MAX_BINS)
    # run exact O(N B Q) linear DP with zero O(B^2) context allocation.
    use_linear = total_bins > _RUNS_MAX_BINS
    context_bytes = np.int64(0) if use_linear else np.int64(8) * ((total_bins + 1) ** 2 + 2 * k)
    per_sample = np.int64(8) * (total_bins * (rmax * k + nb) + q * (2 + u_len)) + context_bytes
    if budget_bytes > 0 and per_sample > 0:
        cs = budget_bytes // per_sample
        if cs < 1:
            cs = np.int64(1)
    else:
        cs = np.int64(m)

    if cs < m and m > 1:
        if use_linear:
            keep_context = False
        else:
            remaining = budget_bytes - m * context_bytes
            keep_context = remaining >= per_sample
            if keep_context:
                cs = remaining // per_sample
        return _search_emissions_chunked(
            emissions,
            index,
            np.int64(m),
            np.int64(cs),
            np.int64(total_bins),
            np.int64(rmax),
            unit,
            bins,
            cands,
            offsets,
            incumbent,
            fz,
            bg,
            bg_pair,
            focal_pair,
            penalty,
            start,
            end,
            upper,
            tol,
            np.bool_(reverse),
            stats,
            np.bool_(keep_context),
        )

    # Step 2 (fast path): Allocate and gather ONLY the m relevant samples in cache-friendly contiguous layout.
    fe = np.empty((m, total_bins, rmax, k))
    be = np.empty((m, total_bins, nb))
    start_s = np.empty((m, q))
    end_s = np.empty((m, q))
    upper_s = np.empty((u_len, m, q))
    _gather_sample_chunk(
        emissions,
        index,
        np.int64(0),
        np.int64(m),
        bins,
        cands,
        offsets,
        bg_pair,
        focal_pair,
        nb,
        k,
        start,
        end,
        upper,
        np.bool_(True),
        fe,
        be,
        start_s,
        end_s,
        upper_s,
        np.bool_(True),
    )

    return _search_core(
        fe,
        be,
        unit,
        bins,
        cands,
        offsets,
        incumbent,
        fz,
        bg,
        penalty,
        start_s,
        end_s,
        upper_s,
        tol,
        np.bool_(reverse),
        stats,
    )


def _search_emissions_impl(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    fz,
    bg,
    penalty,
    start,
    end,
    upper,
    tol,
    reverse,
    budget_bytes,
):
    """Internal search_emissions with configurable sample-chunk byte budget (for unit testing)."""
    return _search_emissions_kernel(
        _ro_f64_list(emissions),
        cols,
        cands,
        offsets,
        focal,
        incumbent,
        first,
        second,
        fz,
        bg,
        penalty,
        start,
        end,
        upper,
        tol,
        bool(reverse),
        np.int64(budget_bytes),
    )


def search_emissions(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    fz,
    bg,
    penalty,
    start,
    end,
    upper,
    tol,
    reverse,
):
    """Filter relevant samples directly from window emissions FIRST (O(N Q) scratch), then allocate
    and gather focal/background emissions ONLY for those relevant samples in cache-friendly sample-outer
    contiguous layout before running the identical seeded search (chunking over samples when the buffer
    would exceed ``_SEARCH_EMISSIONS_BUDGET_BYTES``)."""
    return _search_emissions_kernel(
        _ro_f64_list(emissions),
        cols,
        cands,
        offsets,
        focal,
        incumbent,
        first,
        second,
        fz,
        bg,
        penalty,
        start,
        end,
        upper,
        tol,
        bool(reverse),
        np.int64(_SEARCH_EMISSIONS_BUDGET_BYTES),
    )


search_emissions.kernel_declaration = _search_emissions_kernel.kernel_declaration  # type: ignore[attr-defined]
