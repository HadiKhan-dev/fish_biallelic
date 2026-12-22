"""Set continuation across emission-tied child transmission passages (FP20)."""

import math

import numpy as np

from ...core.kernels import kernel
from ..shared.cohort import dosage_window
from ..shared.observation import misread_ordered, misread_unordered
from ..shared.parameters import YIELD_DIFF_TOLERANCE, YIELD_LOG_FLOOR
from ..shared.yield_loss import (
    _BB_LGAMMA_INV_MIN,
    _PROB_FLOOR,
    library_allele_balance,
)
from .allele_evidence import _bb_log_pq_fast
from .parameters import RELEASE_WINDOW
from .window import site_windows


@kernel(overloads="i64[3], i8[3], i64[1], i64", cache=True, nogil=True)
def _tied_passages(labels, sources, parents, child):
    """Consecutive distinct, fully copied anchors around at least one equal-label bin."""
    bins = labels.shape[2]
    pairs = np.empty((bins // 2, 2), dtype=np.int64)
    count = 0
    left = -1
    equal_between = False
    for b in range(bins):
        if labels[child, 0, b] == labels[child, 1, b]:
            equal_between = True
        elif sources[child, 0, b] < 2 and sources[child, 1, b] < 2:
            if left >= 0 and equal_between:
                for anchor in (left, b):
                    other0 = labels[parents[0], 1 - sources[child, 0, anchor], anchor]
                    other1 = labels[parents[1], 1 - sources[child, 1, anchor], anchor]
                    if other0 == labels[child, 1, anchor] and other1 == labels[child, 0, anchor]:
                        pairs[count, 0], pairs[count, 1] = left, b
                        count += 1
                        break
            left = b
            equal_between = False
    return pairs[:count]


@kernel(
    overloads=(
        "i64[3], i64[1], i8[2]|i8[2]:F, f32[2], f64[2], f64, f64[2], i64[2], f64[2], f64",
        "i64[3], i64[1], i8[2]:F|i8[2]:A, f32[2], f64[2], f64, f64[2]:A, i64[2]:A, f64[2]:A, f64",
    ),
    cache=True, nogil=True,
)
def _bin_evidence(labels, bins, alleles, gl, cohort, eps, flips, own_state, own_flip, allele_misread=0.0):
    """Sum own-site log likelihoods for the four source pairs."""
    em = np.zeros((len(labels), 4), np.float64)
    p = np.empty((2, 2))
    for i, b in enumerate(bins):
        if labels[b, 0, 0] == labels[b, 0, 1] and labels[b, 1, 0] == labels[b, 1, 1]:
            continue
        g0, g1, g2 = float(gl[i, 0]), float(gl[i, 1]), float(gl[i, 2])
        if (
            not (math.isfinite(g0) and math.isfinite(g1) and math.isfinite(g2))
            or (g0 == g1 and g1 == g2)
            or (g0 <= 0.0 and g1 <= 0.0 and g2 <= 0.0)
        ):
            continue
        valid = True
        for k in range(2):
            for h in range(2):
                z = labels[b, k, h]
                a = alleles[z, i]
                if a < 0:
                    valid = False
                f = flips[z, i]
                for t in range(2):
                    if own_state[t, i] == z:
                        f = own_flip[t, i]
                p[k, h] = 1 - f if a == 1 else f
        if not valid or (p[0, 0] == p[0, 1] and p[1, 0] == p[1, 1]):
            continue
        background = cohort[i, 0] * g0 + cohort[i, 1] * g1 + cohort[i, 2] * g2
        g0, g1, g2 = misread_unordered(g0, g1, g2, allele_misread)
        for h in range(4):
            u, v = p[0, h // 2], p[1, h % 2]
            # Symmetric arithmetic for exact exchangeability of the two copies.
            mass = (1 - u) * (1 - v) * g0 + ((1 - u) * v + u * (1 - v)) * g1 + u * v * g2
            val = (1 - eps) * mass + eps * background
            em[b, h] += math.log(val if val > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR)
    return em


@kernel(
    overloads=(
        (
            "i64[3], i64[1], i8[2]|i8[2]:F, f32[2], f64[2], f64, f64[2], i64[2], f64[2], f64, i32[1]:ro, "
            "f64[2]:ro, i32[2]:ro, f64*7"
        ),
        (
            "i64[3], i64[1], i8[2]|i8[2]:F, f32[2], f64[2], f64, f64[2], i64[2], f64[2], f64, i32[1], f64[2], "
            "i32[2], f64*7"
        ),
        (
            "i64[3], i64[1], i8[2]:F|i8[2]:A, f32[2], f64[2], f64, f64[2]:A, i64[2]:A, f64[2]:A, f64, i32[1]:ro, "
            "f64[2]:ro, i32[2]:ro, f64*7"
        ),
        (
            "i64[3], i64[1], i8[2]:F|i8[2]:A, f32[2], f64[2], f64, f64[2]:A, i64[2]:A, f64[2]:A, f64, i32[1], f64[2], "
            "i32[2], f64*7"
        ),
    ),
    cache=True, nogil=True,
)
def _bin_evidence_yield(
    labels,
    bins,
    alleles,
    gl,
    cohort,
    eps,
    flips,
    own_state,
    own_flip,
    allele_misread,
    site_slot,
    state_rho,
    counts_active,
    err_n,
    log_e_n,
    log_1me_n,
    b_alt_n,
    b_ref_n,
    inverse,
    clean_weight,
):
    """Sum own-site log likelihoods for the four source pairs, applying FR10 ordered yield on active sites."""
    em = np.zeros((len(labels), 4), np.float64)
    p = np.empty((2, 2))
    use_lgamma = inverse >= _BB_LGAMMA_INV_MIN
    conc = 1.0 / inverse if use_lgamma else 0.0
    lgamma_conc = math.lgamma(conc) if use_lgamma else 0.0
    bb_lut = np.empty(128, dtype=np.float64)
    if use_lgamma:
        bb_lut[0] = 0.0
        acc_d = 0.0
        for d in range(1, 128):
            acc_d -= math.log(conc + float(d - 1))
            bb_lut[d] = acc_d
    one_me = 1.0 - err_n
    p_eq = b_alt_n * one_me + b_ref_n * err_n
    q_eq = b_ref_n * one_me + b_alt_n * err_n
    l01_h = np.empty(4, dtype=np.float64)
    l10_h = np.empty(4, dtype=np.float64)
    g01_h = np.empty(4, dtype=np.float64)
    g10_h = np.empty(4, dtype=np.float64)
    for i, b in enumerate(bins):
        if labels[b, 0, 0] == labels[b, 0, 1] and labels[b, 1, 0] == labels[b, 1, 1]:
            continue
        valid = True
        for k in range(2):
            for h in range(2):
                z = labels[b, k, h]
                a = alleles[z, i]
                if a < 0:
                    valid = False
                f = flips[z, i]
                for t in range(2):
                    if own_state[t, i] == z:
                        f = own_flip[t, i]
                p[k, h] = 1 - f if a == 1 else f
        if not valid:
            continue
        g0, g1, g2 = float(gl[i, 0]), float(gl[i, 1]), float(gl[i, 2])
        q0, q1, q2 = cohort[i, 0], cohort[i, 1], cohort[i, 2]
        slot = site_slot[i]
        use_y = False
        rho_spread = 0.0
        ref = np.int64(0)
        alt = np.int64(0)
        if slot >= 0:
            ref = np.int64(counts_active[slot, 0])
            alt = np.int64(counts_active[slot, 1])
            dp = ref + alt
            if dp > 0:
                r00 = state_rho[labels[b, 0, 0], slot]
                r01 = state_rho[labels[b, 0, 1], slot]
                r10 = state_rho[labels[b, 1, 0], slot]
                r11 = state_rho[labels[b, 1, 1], slot]
                r_min = r00 if r00 <= r01 else r01
                if r10 < r_min:
                    r_min = r10
                if r11 < r_min:
                    r_min = r11
                r_max = r00 if r00 >= r01 else r01
                if r10 > r_max:
                    r_max = r10
                if r11 > r_max:
                    r_max = r11
                rho_spread = r_max - r_min
                if rho_spread > YIELD_DIFF_TOLERANCE:
                    use_y = True
        if use_y:
            # C^1 smoothstep log-linear transition between normalized VCF GLs (rho_spread <= YIELD_DIFF_TOLERANCE)
            # and exact ordered Beta-Binomial yield likelihoods (rho_spread >= 10 * YIELD_DIFF_TOLERANCE), matching
            # science.shared.yield_loss (D10-15) and preserving exact hemizygous continuity at rx = 0, ry > 0.
            if rho_spread >= 10.0 * YIELD_DIFF_TOLERANCE:
                w_y = 1.0
            else:
                u_y = (rho_spread - YIELD_DIFF_TOLERANCE) / (9.0 * YIELD_DIFF_TOLERANCE)
                w_y = u_y * u_y * (3.0 - 2.0 * u_y)
            w_y *= clean_weight
            if use_lgamma:
                bb_depth = bb_lut[dp] if dp < 128 else (lgamma_conc - math.lgamma(dp + conc))
            else:
                bb_depth = 0.0
            l00 = alt * log_e_n + ref * log_1me_n
            l11 = ref * log_e_n + alt * log_1me_n
            l_eq = _bb_log_pq_fast(alt, ref, p_eq, q_eq, inverse, conc, bb_depth)
            l_top = l00 if l00 >= l11 else l11
            if l_eq > l_top:
                l_top = l_eq
            for h in range(4):
                rx = state_rho[labels[b, 0, h // 2], slot]
                ry = state_rho[labels[b, 1, h % 2], slot]
                if rx != ry:
                    # Normalize (rx, ry) by max(rx, ry) and scale BB inverse concentration by
                    # h_mix = 4 * rx * ry / (rx + ry)^2, matching ordered_yield_het_logs exactly (BH06-02).
                    r_max_h = rx if rx >= ry else ry
                    if r_max_h > 0.0:
                        sx = rx / r_max_h
                        sy = ry / r_max_h
                        ax10 = sx * b_alt_n
                        ry10 = sy * b_ref_n
                        den10 = ax10 + ry10
                        if den10 > 0.0:
                            w10 = ax10 / den10
                            v10 = ry10 / den10
                        else:
                            w10 = b_alt_n
                            v10 = b_ref_n
                        ay01 = sy * b_alt_n
                        rx01 = sx * b_ref_n
                        den01 = ay01 + rx01
                        if den01 > 0.0:
                            w01 = ay01 / den01
                            v01 = rx01 / den01
                        else:
                            w01 = b_alt_n
                            v01 = b_ref_n
                        s_sum = sx + sy
                        inv_eff = ((4.0 * sx * sy) / (s_sum * s_sum)) * inverse if inverse > 0.0 else 0.0
                    else:
                        w10 = b_alt_n
                        v10 = b_ref_n
                        w01 = b_alt_n
                        v01 = b_ref_n
                        inv_eff = inverse
                    p10 = w10 * one_me + v10 * err_n
                    q10 = v10 * one_me + w10 * err_n
                    p01 = w01 * one_me + v01 * err_n
                    q01 = v01 * one_me + w01 * err_n
                    if inv_eff >= _BB_LGAMMA_INV_MIN:
                        conc_eff = 1.0 / inv_eff
                        if dp <= 24:
                            prod = conc_eff
                            for j_d in range(1, dp):
                                prod *= conc_eff + j_d
                            bb_eff = -math.log(prod)
                        else:
                            bb_eff = math.lgamma(conc_eff) - math.lgamma(dp + conc_eff)
                    else:
                        conc_eff = 0.0
                        bb_eff = 0.0
                    l10_v = _bb_log_pq_fast(alt, ref, p10, q10, inv_eff, conc_eff, bb_eff)
                    l01_v = _bb_log_pq_fast(alt, ref, p01, q01, inv_eff, conc_eff, bb_eff)
                else:
                    l01_v = l_eq
                    l10_v = l_eq
                l01_h[h] = l01_v
                l10_h[h] = l10_v
                if l01_v > l_top:
                    l_top = l01_v
                if l10_v > l_top:
                    l_top = l10_v
            if w_y >= 1.0:
                g00_c = math.exp(l00 - l_top)
                g11_c = math.exp(l11 - l_top)
                g_eq_c = math.exp(l_eq - l_top)
                for h in range(4):
                    g01_h[h] = math.exp(l01_h[h] - l_top)
                    g10_h[h] = math.exp(l10_h[h] - l_top)
            else:
                g_max = g0 if g0 >= g1 else g1
                if g2 > g_max:
                    g_max = g2
                if math.isfinite(g0) and math.isfinite(g1) and math.isfinite(g2) and g_max > 0.0:
                    inv_gm = 1.0 / g_max
                    g0s, g1s, g2s = g0 * inv_gm, g1 * inv_gm, g2 * inv_gm
                else:
                    g0s = g1s = g2s = 1.0
                lg0 = math.log(g0s if g0s > 1e-300 else 1e-300)
                lg1 = math.log(g1s if g1s > 1e-300 else 1e-300)
                lg2 = math.log(g2s if g2s > 1e-300 else 1e-300)
                one_mw = 1.0 - w_y
                m00 = one_mw * lg0 + w_y * (l00 - l_top)
                m11 = one_mw * lg2 + w_y * (l11 - l_top)
                m_eq = one_mw * lg1 + w_y * (l_eq - l_top)
                m_top = m00 if m00 >= m11 else m11
                if m_eq > m_top:
                    m_top = m_eq
                for h in range(4):
                    v01 = one_mw * lg1 + w_y * (l01_h[h] - l_top)
                    v10 = one_mw * lg1 + w_y * (l10_h[h] - l_top)
                    l01_h[h] = v01
                    l10_h[h] = v10
                    if v01 > m_top:
                        m_top = v01
                    if v10 > m_top:
                        m_top = v10
                g00_c = math.exp(m00 - m_top)
                g11_c = math.exp(m11 - m_top)
                g_eq_c = math.exp(m_eq - m_top)
                for h in range(4):
                    g01_h[h] = math.exp(l01_h[h] - m_top)
                    g10_h[h] = math.exp(l10_h[h] - m_top)
            bg_c = (q0 * g00_c + q2 * g11_c) + q1 * g_eq_c
            for h in range(4):
                h0, h1 = h // 2, h % 2
                u, v = p[0, h0], p[1, h1]
                c00, c01, c10, c11 = misread_ordered(g00_c, g01_h[h], g10_h[h], g11_c, allele_misread)
                mass = ((1.0 - u) * (1.0 - v) * c00 + u * v * c11) + (
                    (1.0 - u) * v * c01 + u * (1.0 - v) * c10
                )
                val = (1.0 - eps) * mass + eps * bg_c
                em[b, h] += math.log(val if val > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR)
        else:
            if (
                not (math.isfinite(g0) and math.isfinite(g1) and math.isfinite(g2))
                or (g0 == g1 and g1 == g2)
                or (g0 <= 0.0 and g1 <= 0.0 and g2 <= 0.0)
                or (p[0, 0] == p[0, 1] and p[1, 0] == p[1, 1])
            ):
                continue
            background = (q0 * g0 + q2 * g2) + q1 * g1
            t0, t1, t2 = misread_unordered(g0, g1, g2, allele_misread)
            for h in range(4):
                h0, h1 = h // 2, h % 2
                u, v = p[0, h0], p[1, h1]
                # Symmetric arithmetic for exact exchangeability of the two copies.
                mass = ((1.0 - u) * (1.0 - v) * t0 + u * v * t2) + ((1.0 - u) * v + u * (1.0 - v)) * t1
                val = (1.0 - eps) * mass + eps * background
                em[b, h] += math.log(val if val > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR)
    return em


@kernel(overloads="f64[2], f64[2], i64[3], i64[2], i64[2]", cache=True, nogil=True)
def _continuation_odds(em, switch, labels, focal, pairs):
    """Log odds for matching versus differing endpoint reversals, using both flanks."""
    B = len(em)
    trans = np.empty((B - 1, 4, 4))
    for b in range(B - 1):
        for a in range(4):
            for h in range(4):
                s0, s1 = switch[0, b], switch[1, b]
                trans[b, a, h] = math.log(s0 if a // 2 != h // 2 else 1 - s0) + math.log(
                    s1 if a % 2 != h % 2 else 1 - s1
                )
    alpha = np.empty_like(em)
    beta = np.empty_like(em)
    m0 = float(np.max(em[0]))
    if math.isfinite(m0):
        alpha[0] = em[0] - m0  # uniform initial law, normalized by a common constant
    else:
        alpha[0] = -np.inf
    beta[-1] = 0.0
    for j in range(1, B):
        b = B - 1 - j
        for h in range(4):
            f = -np.inf
            g = -np.inf
            for a in range(4):
                f = np.logaddexp(f, alpha[j - 1, a] + trans[j - 1, a, h])
                g = np.logaddexp(g, trans[b, h, a] + em[b + 1, a] + beta[b + 1, a])
            alpha[j, h] = f + em[j, h]
            beta[b, h] = g
        ma = float(np.max(alpha[j]))
        if math.isfinite(ma):
            alpha[j] -= ma
        else:
            alpha[j] = -np.inf
        mb = float(np.max(beta[b]))
        if math.isfinite(mb):
            beta[b] -= mb
        else:
            beta[b] = -np.inf
    margins = np.empty(len(pairs))
    for i, (left, right) in enumerate(pairs):
        # Two restricted forwards share every normalization constant.
        m = np.full((2, 4), -np.inf)
        for a in range(4):
            for u in range(2):
                if labels[left, 0, a // 2] == focal[u, left] and labels[left, 1, a % 2] == focal[1 - u, left]:
                    m[u, a] = alpha[left, a]
        n = np.empty_like(m)
        for b in range(left + 1, right + 1):
            for u in range(2):
                for h in range(4):
                    f = -np.inf
                    for a in range(4):
                        f = np.logaddexp(f, m[u, a] + trans[b - 1, a, h])
                    n[u, h] = f + em[b, h]
            mn = float(np.max(n))
            if math.isfinite(mn):
                m[:] = n - mn
            else:
                m[:] = -np.inf
        mass = np.full(2, -np.inf)
        for h in range(4):
            for u in range(2):
                if labels[right, 0, h // 2] == focal[u, right] and labels[right, 1, h % 2] == focal[1 - u, right]:
                    for v in range(2):
                        mass[u ^ v] = np.logaddexp(mass[u ^ v], m[v, h] + beta[right, h])
        if mass[0] == -np.inf and mass[1] == -np.inf:
            margins[i] = -np.inf
        else:
            margins[i] = mass[0] - mass[1]
    return margins


def _contiguous_slice(arr: np.ndarray, left: int, right: int, *, allow_f: bool = False) -> np.ndarray:
    """Return a zero-copy view of ``arr[:, left:right]`` when already C- (or allowed F-) contiguous."""
    view = arr if (left == 0 and right == arr.shape[1]) else arr[:, left:right]
    if view.flags.c_contiguous or (allow_f and view.flags.f_contiguous):
        return view
    return np.ascontiguousarray(view)


def _slice_view(arr: np.ndarray, left: int, right: int) -> np.ndarray:
    """Return a zero-copy view of ``arr[:, left:right]`` (strided view accepted by ``:A`` overloads)."""
    return arr if (left == 0 and right == arr.shape[1]) else arr[:, left:right]


def transmission_breaks(model, child, ctx, flips):
    """Symmetric interior boundaries (left + 1, right) of passages below the set-continuation odds, ascending."""
    parents = model.par[child]
    if parents[0] < 0 or parents[1] < 0:
        return ()
    passages = _tied_passages(model.X, model.V, parents, child)
    if len(passages) == 0:
        return ()

    fitted = model.X[child]
    copied = model.V[child] < 2
    labels = np.empty((model.B, 2, 2), dtype=np.int64)
    rate = np.exp(model.mmove)
    switch = np.empty((2, len(rate)))
    for slot, parent in enumerate(parents):
        labels[:, slot, :] = np.where(copied[slot, :, None], model.X[parent].T, fitted[slot, :, None])
        switch[slot] = np.where(copied[slot, 1:] & copied[slot, :-1], rate, 0.5)

    yctx = ctx.yield_ctx
    y_active = yctx is not None and yctx.corrected[child] < 1.0
    if y_active:
        y_slot = yctx.table.site_slot
        y_rho = yctx.table.state_rho
        y_counts = yctx.counts_active[child]
        err_c = min(max(float(yctx.error[child]), _PROB_FLOOR), 1.0 - _PROB_FLOOR)
        log_e_n = math.log(err_c)
        log_1me_n = math.log1p(-err_c)
        b_alt_n, b_ref_n = library_allele_balance(err_c, float(yctx.het[child]))
        y_inv = float(yctx.inverse)

    # Native release maps independent child/solve pairs in parallel. Within each
    # pair the recursions depend on adjacent bins, and passages have disjoint interiors.
    eps_rel = float(ctx.robust_epsilon if ctx.release_epsilon is None else ctx.release_epsilon)
    emissions = np.zeros((model.B, 4), np.float64)
    n_sites = len(ctx.site_bin)
    win_size = max(1, int(RELEASE_WINDOW))
    full_contig = (
        (ctx.site_alleles.flags.c_contiguous or ctx.site_alleles.flags.f_contiguous)
        and all(a.flags.c_contiguous for a in flips)
        and isinstance(ctx.site_cohort, np.ndarray)
        and ctx.site_cohort.flags.c_contiguous
    )
    windows = ((0, n_sites),) if (not ctx.windowed and full_contig) else site_windows(ctx.site_bin, window=win_size)
    active_bin = (labels[:, 0, 0] != labels[:, 0, 1]) | (labels[:, 1, 0] != labels[:, 1, 1])
    for left, right in windows:
        if right == left:
            continue
        step = (right - left) if (left == 0 and right == n_sites and full_contig) else win_size
        for s_lo in range(left, right, step):
            s_hi = min(right, s_lo + step)
            bins = ctx.site_bin[s_lo:s_hi]
            first, last = int(bins[0]), int(bins[-1]) + 1
            if not np.any(active_bin[first:last]):
                continue
            win_alleles = _slice_view(ctx.site_alleles, s_lo, s_hi)
            win_flips = tuple(_slice_view(a, s_lo, s_hi) for a in flips)
            win_cohort = dosage_window(ctx.site_cohort, s_lo, s_hi)
            if y_active and bool(np.any(y_slot[s_lo:s_hi] >= 0)):
                chunk_em = _bin_evidence_yield(
                    labels[first:last],
                    bins - first,
                    win_alleles,
                    ctx.site_gl[s_lo:s_hi],
                    win_cohort,
                    eps_rel,
                    *win_flips,
                    ctx.allele_misread,
                    y_slot[s_lo:s_hi],
                    y_rho,
                    y_counts,
                    err_c,
                    log_e_n,
                    log_1me_n,
                    float(b_alt_n),
                    float(b_ref_n),
                    y_inv,
                    1.0 - float(yctx.corrected[child]),
                )
            else:
                chunk_em = _bin_evidence(
                    labels[first:last],
                    bins - first,
                    win_alleles,
                    ctx.site_gl[s_lo:s_hi],
                    win_cohort,
                    eps_rel,
                    *win_flips,
                    ctx.allele_misread,
                )
            emissions[first:last] += chunk_em
    odds = _continuation_odds(emissions, switch, labels, fitted, passages)
    posterior = ctx.config.set_posterior
    threshold = math.log(posterior / (1 - posterior))
    return tuple(sorted({int(b) for left, right in passages[~(odds >= threshold)] for b in (left + 1, right)}))
