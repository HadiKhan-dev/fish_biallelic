"""Conditional read likelihood increments for the preliminary copying filter.

Every diploid recipient pair has its own posterior over read origin and foreign donor.
At a bin edge the pilot mixes these distributions over predecessor pairs using the
initial copying law, before the fitted chain's fidelity states and EM updates. Its
increments are then fixed for fitting and decoding. This projects read history onto
current recipient labels and does not condition that history on future observations.

For D labels including background and C own read classes, a sample with L sites and B
bins costs O(L D² (C² + D) + B D² (C + D)) and O(D² (C + D)) private state in addition
to the shared site tables, compressed runs and output. Samples are independent.
"""
from __future__ import annotations

import math

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel
from ..shared.observation import misread_ordered
from .read_factor import configuration_weights, swap_classes
from .read_operator import ALLELE_FACTOR_ROWS, _compact_codes, _fill_coherent_runs, _plan_coherent_runs

__all__ = ["coherent_likelihood", "history_bytes"]

# Dimension-only tile for locality. Pair histories are advanced in chronological
# order. The five transition factors depend only on the sample and site.
_SITE_TILE = 8


def history_bytes(labels: int, classes: int) -> int:
    """Private filter arrays for one active sample, in bytes.

    Labels include background, classes count own read classes. Each triangular
    pair, label row and total has one weight, two class vectors and a donor
    vector. Scratch includes three class vectors and the site tile. Each ordered
    allele code needs own factors, two heterozygote shift vectors, two donor
    endpoints, one background term and a readiness flag.
    """
    pairs = labels * (labels + 1) // 2
    tile = _SITE_TILE * (5 + ALLELE_FACTOR_ROWS * (3 * classes + 4))
    return 8 * ((pairs + labels + 1) * (2 * classes + labels + 1) + 3 * classes + tile)


@kernel(overloads="i64[1]*2, f64[1], f64, i64[1], f64[1], f64[2]*4, f64[1]", cache=True, nogil=True)
def _transport(first, second, prior, reset, swap, weights, own, donor, conditional, rows, total):
    """Apply Tᵀ X T to each feature, with T = (1 − reset) I + reset 1 priorᵀ.

    Weight is per ordered pair. The stored triangle contributes both orientations
    off diagonal. Swapping homologues permutes own classes and the conditional
    class law given foreign occupancy, while leaving donor identity unchanged.
    Mix the latter class law with its joint foreign mass and divide afterwards.
    """
    if reset == 0.0:
        # At the identity transition only the pair weights need normalization.
        # Leave conditional laws intact even for a vanishingly unlikely pair.
        normalizer = 0.0
        for p in range(len(first)):
            normalizer += weights[p] * (1 if first[p] == second[p] else 2)
        if normalizer > 0.0:
            for p in range(len(first)):
                weights[p] /= normalizer
        return
    classes, labels = own.shape[1], donor.shape[1]
    total[:] = 0.0
    rows[:, :] = 0.0
    # Each row contains total pair weight, joint donor weights, joint own weights
    # and joint class weights for a foreign read, in this order.
    for p in range(len(first)):
        x, y = first[p], second[p]
        mass = weights[p]
        rows[x, 0] += mass
        foreign = 0.0
        for j in range(labels):
            value = donor[p, j] * mass
            rows[x, 1 + j] += value
            foreign += value
        for j in range(classes):
            rows[x, 1 + labels + j] += own[p, j] * mass
            rows[x, 1 + labels + classes + j] += conditional[p, j] * foreign
        if x != y:
            rows[y, 0] += mass
            for j in range(labels):
                rows[y, 1 + j] += donor[p, j] * mass
            for j in range(classes):
                u = swap[j]
                rows[y, 1 + labels + u] += own[p, j] * mass
                rows[y, 1 + labels + classes + u] += conditional[p, j] * foreign
    for i in range(labels):
        for j in range(len(total)):
            total[j] += rows[i, j]

    # Expand the two independent track redraws. Column sums are reflected row sums.
    keep = 1.0 - reset
    for p in range(len(first)):
        x, y = first[p], second[p]
        same = keep * keep * weights[p]
        left = keep * reset * prior[y]
        right = keep * reset * prior[x]
        redraw = reset * reset * prior[x] * prior[y]
        new = same + left * rows[x, 0] + right * rows[y, 0] + redraw * total[0]
        if new <= 0.0:
            weights[p] = 0.0
            continue
        inv = 1.0 / new
        use_inv = math.isfinite(inv)
        weights[p] = new / total[0] if total[0] > 0.0 else 0.0
        old_foreign, new_foreign = 0.0, 0.0
        for j in range(labels):
            k = 1 + j
            value = same * donor[p, j]
            old_foreign += value
            value += left * rows[x, k] + right * rows[y, k] + redraw * total[k]
            donor[p, j] = value * inv if use_inv else value / new
            new_foreign += value
        for j in range(classes):
            k = 1 + labels + j
            mirror = 1 + labels + swap[j]
            own_num = same * own[p, j] + left * rows[x, k] + right * rows[y, mirror] + redraw * total[k]
            own[p, j] = own_num * inv if use_inv else own_num / new
            if new_foreign > 0.0:
                conditional[p, j] = (
                    old_foreign * conditional[p, j] + left * rows[x, k + classes]
                    + right * rows[y, mirror + classes] + redraw * total[k + classes]
                ) / new_foreign


# The same arithmetic runs at every width. Passing None specializes the common
# five-class loops at compile time. Other widths share one integer overload.
_FILTER_INPUTS = (
    "i64[1]*3, f64[2], i64[2], f64[4], f64[3], f64[4], f64[3]*2, f64[2], f64[3], f64[2], f64[1],"
    " f64*2, f64[2], f64[1], b[1], f64[2], f64[1], i64[2]*2, i64[1]*2, f64[3], f64[2],"
    " f64[3], f64[2], f64[3], f64[3]*2, f64[2], f64[1]*2, i64[1], i64, i64[1]*2, none|i64"
)


@kernel(overloads="i64, " + _FILTER_INPUTS, cache=True, nogil=True)
def _filter_sample(
    s, stops, first, second, alt, codes, transition_own, law_own, kappa_own, r_ref, r_alt, loss_site,
    gl, cohort, miss, epsilon, allele_misread, survival, foreign_depth, bypass, initial, pi_d,
    bin_k0, bin_k1, sched_site, sched_run, run_chain, run_for, run_fa, run_fv, run_ff,
    scales, raw, inv_design, prior, resets, swap, entry_t, shift_h2, shift_h1, class_count,
):
    """One forward sweep over the compressed schedule of one sample."""
    _, pairs, n_bins = scales.shape
    C = 5 if class_count is None else class_count
    D = len(pi_d)
    named = alt.shape[0] - 1
    if bypass[s]:
        scales[s, :, :] = 0.0
        return
    a_owns = np.empty((pairs, C))
    q_owns = np.empty((pairs, C))
    a_fors = np.empty((pairs, D))
    new_own = np.empty(C)
    own_tr = np.empty(C)
    new_q_own = np.empty(C)
    # Only the site coefficients are common. Each pair keeps its own history,
    # including the donor posterior and the conditional class distribution.
    width = 3 * C + 3
    pattern = np.empty((_SITE_TILE * ALLELE_FACTOR_ROWS, width))
    ready = np.empty(_SITE_TILE * ALLELE_FACTOR_ROWS, np.int64)
    m = foreign_depth[s]
    p0 = math.exp(-m)
    p1 = -math.expm1(-m)
    has_for = m > 0.0
    for p in range(pairs):
        for c in range(C):
            a_owns[p, c] = initial[s, c]
            q_owns[p, c] = law_own[entry_t, s, c]
        for d in range(D):
            a_fors[p, d] = initial[s, C] * pi_d[d]
    for b in range(n_bins):
        for p in range(pairs):
            scales[s, p, b] = 0.0
    # Keep all pair histories, move over a small cache-resident slice of the shared site tape.
    tile = _SITE_TILE
    factors = np.empty((tile, 5))
    weights = np.empty(pairs)
    rows = np.empty((D, 2 * C + D + 1))
    total = np.empty(2 * C + D + 1)
    for p in range(pairs):
        weights[p] = prior[first[p]] * prior[second[p]]
    for b in range(n_bins):
        end = int(bin_k1[s, b])
        for lo in range(int(bin_k0[s, b]), end, tile):
            hi = min(lo + tile, end)
            for k in range(lo, hi):
                if int(sched_run[k]) >= 0:
                    continue
                t = int(sched_site[k])
                phi = survival[s, t]
                q = math.exp(-m * (1.0 - phi))
                p01 = -math.expm1(-m * (1.0 - phi))
                leave = p0 * (p01 / p1) if has_for else 1.0 - phi
                if has_for:
                    p_surv = -math.expm1(-m * phi) / p1
                    p_fresh = (1.0 - leave) - p_surv
                    if p_fresh < 0.0:
                        p_fresh = 0.0
                else:
                    p_surv = 0.0
                    p_fresh = 1.0 - leave

                factors[k - lo, 0] = q
                factors[k - lo, 1] = p01
                factors[k - lo, 2] = leave
                factors[k - lo, 3] = p_surv
                factors[k - lo, 4] = p_fresh
            for idx in range(ALLELE_FACTOR_ROWS * (hi - lo)):
                ready[idx] = 0
            for p in range(pairs):
                a_own = a_owns[p]
                q_own = q_owns[p]
                a_for = a_fors[p]
                x = first[p]
                y = second[p]
                same = (x == y) and (x < named)
                ll_untemp = scales[s, p, b]
                for k in range(lo, hi):
                    t = int(sched_site[k])
                    r_idx_run = int(sched_run[k])

                    sum_own = 0.0
                    for i in range(C):
                        sum_own += a_own[i]
                    sum_for = 0.0
                    for d in range(D):
                        sum_for += a_for[d]

                    if r_idx_run >= 0:
                        for j in range(C):
                            acc = sum_for * run_chain[r_idx_run, C, j]
                            for i in range(C):
                                acc += a_own[i] * run_chain[r_idx_run, i, j]
                            new_own[j] = acc
                        if has_for:
                            a_s = run_for[r_idx_run, 0]
                            fresh_mass = run_for[r_idx_run, 1] * sum_own + run_for[r_idx_run, 2] * sum_for
                            prior_for_tot = 0.0
                            for d in range(D):
                                val = a_s * a_for[d] + fresh_mass * pi_d[d]
                                a_for[d] = val
                                prior_for_tot += val
                            if prior_for_tot > 0.0:
                                inv_tf = 1.0 / prior_for_tot
                                use_inv_tf = math.isfinite(inv_tf)
                                for j in range(C):
                                    acc_q = sum_for * run_fv[r_idx_run, j]
                                    for i in range(C):
                                        acc_q += (
                                            a_own[i] * run_fa[r_idx_run, i, j]
                                            + (sum_for * q_own[i]) * run_ff[r_idx_run, i, j]
                                        )
                                    new_q_own[j] = acc_q * inv_tf if use_inv_tf else acc_q / prior_for_tot
                            else:
                                last_t = t if t >= 0 else int(stops[b]) - 1
                                for j in range(C):
                                    new_q_own[j] = law_own[last_t, s, j]
                            for j in range(C):
                                q_own[j] = new_q_own[j]
                        else:
                            prior_for_tot = 0.0
                            for d in range(D):
                                a_for[d] = 0.0
                        for j in range(C):
                            a_own[j] = new_own[j]
                    else:
                        q = factors[k - lo, 0]
                        p01 = factors[k - lo, 1]
                        leave = factors[k - lo, 2]
                        p_surv = factors[k - lo, 3]
                        p_fresh = factors[k - lo, 4]
                        for j in range(C):
                            acc = 0.0
                            for i in range(C):
                                acc += a_own[i] * transition_own[t, s, i, j]
                            own_tr[j] = acc
                            new_own[j] = q * acc + leave * sum_for * law_own[t, s, j]

                        if has_for:
                            stay_f = (1.0 - leave) * sum_for
                            tot_f = p01 * sum_own + stay_f
                            if tot_f > 0.0:
                                inv_tf = 1.0 / tot_f
                                use_inv_tf = math.isfinite(inv_tf)
                                for j in range(C):
                                    acc_q = 0.0
                                    for i in range(C):
                                        acc_q += q_own[i] * transition_own[t, s, i, j]
                                    num_q = p01 * own_tr[j] + stay_f * acc_q
                                    new_q_own[j] = num_q * inv_tf if use_inv_tf else num_q / tot_f
                            else:
                                for j in range(C):
                                    new_q_own[j] = law_own[t, s, j]
                            for j in range(C):
                                q_own[j] = new_q_own[j]
                        for j in range(C):
                            a_own[j] = new_own[j]

                        fresh_mass = p01 * sum_own + p_fresh * sum_for
                        prior_for_tot = 0.0
                        for d in range(D):
                            val = p_surv * a_for[d] + fresh_mass * pi_d[d]
                            a_for[d] = val
                            prior_for_tot += val

                    if t < 0:
                        continue

                    # Distinguish two copies of the same unresolved named
                    # founder (one shared draw) from two independent draws.
                    # Arbitrary fractional inputs can lack a compact code.
                    code = 0
                    if codes.size:
                        code = 4 * codes[t, x] + codes[t, y]
                        if same and codes[t, x] == 2:
                            code = ALLELE_FACTOR_ROWS - 1
                    slot = (k - lo) * ALLELE_FACTOR_ROWS + code
                    # A pair can enter with no foreign mass. A later pair
                    # with the same calls can still need the donor factors.
                    need = 2 if has_for and prior_for_tot > 0.0 else 1
                    if not codes.size or ready[slot] < need:
                        g0 = gl[s, t, 0]
                        g1 = gl[s, t, 1]
                        g2 = gl[s, t, 2]
                        bg = cohort[s, t]
                        w00, w01, w10, w11 = configuration_weights(alt[x, t], alt[y, t], bool(same))
                        w00, w01, w10, w11 = misread_ordered(w00, w01, w10, w11, allele_misread)

                        p_pair = w00 * g0 + (w01 + w10) * g1 + w11 * g2
                        mixed = (1.0 - epsilon) * p_pair + epsilon * bg
                        if mixed <= 0.0:
                            continue

                        for c in range(C):
                            num = (
                                w00 * g0 * kappa_own[s, t, 0, c]
                                + (w01 * kappa_own[s, t, 1, c] + w10 * kappa_own[s, t, 2, c]) * g1
                                + w11 * g2 * kappa_own[s, t, 3, c]
                            )
                            rc = ((1.0 - epsilon) * num + epsilon * bg) / mixed
                            pattern[slot, c] = rc

                        if has_for and prior_for_tot > 0.0:
                            inv_mix = 1.0 / mixed
                            om_e = 1.0 - epsilon
                            c_bg = (epsilon * bg) * inv_mix
                            hom_ref = om_e * (w00 * g0 * r_ref[s, t, 0] + w11 * g2 * r_ref[s, t, 3]) * inv_mix
                            hom_alt = om_e * (w00 * g0 * r_alt[s, t, 0] + w11 * g2 * r_alt[s, t, 3]) * inv_mix
                            # Decompose heterozygous foreign emission on allele-loss sites into unmissed shifted
                            # branch (1 - het_w) plus missed survivor homozygote branch (het_w * r_ref/r_alt[survivor]).
                            ms = miss[t]
                            het_w = 0.0
                            survivor = np.int64(0)
                            if ms != 0.0 and g1 > 0.0:
                                if ms > 0.0:
                                    survivor = np.int64(0)
                                    het_w = min(1.0, ms * g0 / g1)
                                else:
                                    survivor = np.int64(3)
                                    het_w = min(1.0, (-ms) * g2 / g1)
                                het_miss_w = het_w * om_e * (w01 + w10) * g1 * inv_mix
                                hom_ref += het_miss_w * r_ref[s, t, survivor]
                                hom_alt += het_miss_w * r_alt[s, t, survivor]
                            ls = loss_site[s, t]
                            om_ls = 1.0 - ls
                            for c in range(C):
                                s1 = shift_h1[c]
                                s2 = shift_h2[c]
                                if het_w != 0.0:
                                    ks_c = het_w * kappa_own[s, t, survivor, c]
                                    ks_s1 = het_w * kappa_own[s, t, survivor, s1]
                                    ks_s2 = het_w * kappa_own[s, t, survivor, s2]
                                    k1c = max(0.0, kappa_own[s, t, 1, c] - ks_c)
                                    k2c = max(0.0, kappa_own[s, t, 2, c] - ks_c)
                                    k1_0 = ls * k1c + om_ls * max(0.0, kappa_own[s, t, 1, s1] - ks_s1)
                                    k1_1 = ls * k1c + om_ls * max(0.0, kappa_own[s, t, 1, s2] - ks_s2)
                                    k2_0 = ls * k2c + om_ls * max(0.0, kappa_own[s, t, 2, s2] - ks_s2)
                                    k2_1 = ls * k2c + om_ls * max(0.0, kappa_own[s, t, 2, s1] - ks_s1)
                                else:
                                    k1_0 = ls * kappa_own[s, t, 1, c] + om_ls * kappa_own[s, t, 1, s1]
                                    k1_1 = ls * kappa_own[s, t, 1, c] + om_ls * kappa_own[s, t, 1, s2]
                                    k2_0 = ls * kappa_own[s, t, 2, c] + om_ls * kappa_own[s, t, 2, s2]
                                    k2_1 = ls * kappa_own[s, t, 2, c] + om_ls * kappa_own[s, t, 2, s1]
                                hr = om_e * (w01 * k1_0 + w10 * k2_0) * g1 * inv_mix
                                ha = om_e * (w01 * k1_1 + w10 * k2_1) * g1 * inv_mix
                                pattern[slot, C + c] = hr
                                pattern[slot, 2 * C + c] = ha
                            pattern[slot, 3 * C] = hom_ref
                            pattern[slot, 3 * C + 1] = hom_alt
                            pattern[slot, 3 * C + 2] = c_bg
                            ready[slot] = 2
                        else:
                            ready[slot] = 1
                    for c in range(C):
                        a_own[c] *= pattern[slot, c]
                    if need == 2:
                        hom_ref = pattern[slot, 3 * C]
                        hom_alt = pattern[slot, 3 * C + 1]
                        c_bg = pattern[slot, 3 * C + 2]
                        het_ref_bar = 0.0
                        het_alt_bar = 0.0
                        for c in range(C):
                            het_ref_bar += q_own[c] * pattern[slot, C + c]
                            het_alt_bar += q_own[c] * pattern[slot, 2 * C + c]
                        ad_bar = 0.0
                        inv_pft = 1.0 / prior_for_tot
                        use_inv_pft = math.isfinite(inv_pft)
                        # The conditional likelihood is affine in donor ALT. Interpolate nonnegative endpoints.
                        f0 = hom_ref + (1.0 - allele_misread) * het_ref_bar + allele_misread * het_alt_bar + c_bg
                        f1 = hom_alt + allele_misread * het_ref_bar + (1.0 - allele_misread) * het_alt_bar + c_bg
                        for d in range(D):
                            ad = alt[d, t]
                            ad_bar += (a_for[d] * inv_pft if use_inv_pft else a_for[d] / prior_for_tot) * ad
                            a_for[d] *= (1.0 - ad) * f0 + ad * f1
                        ad_obs_bar = allele_misread + (1.0 - 2.0 * allele_misread) * ad_bar
                        hom_bar = (1.0 - ad_bar) * hom_ref + ad_bar * hom_alt
                        q_tot = 0.0
                        for c in range(C):
                            qv = q_own[c] * (
                                hom_bar + (1.0 - ad_obs_bar) * pattern[slot, C + c]
                                + ad_obs_bar * pattern[slot, 2 * C + c] + c_bg
                            )
                            q_own[c] = qv
                            q_tot += qv
                        if q_tot > 0.0:
                            inv_q = 1.0 / q_tot
                            if math.isfinite(inv_q):
                                for c in range(C):
                                    q_own[c] *= inv_q
                            else:
                                for c in range(C):
                                    q_own[c] /= q_tot
                        else:
                            for c in range(C):
                                q_own[c] = law_own[t, s, c]
                    tot = 0.0
                    for c in range(C):
                        tot += a_own[c]
                    for d in range(D):
                        tot += a_for[d]
                    if tot > 0.0:
                        ll_untemp += math.log(tot)
                        inv_t = 1.0 / tot
                        if math.isfinite(inv_t):
                            for c in range(C):
                                a_own[c] *= inv_t
                            for d in range(D):
                                a_for[d] *= inv_t
                        else:
                            for c in range(C):
                                a_own[c] /= tot
                            for d in range(D):
                                a_for[d] /= tot
                    else:
                        for c in range(C):
                            a_own[c] = p0 * law_own[t, s, c]
                        for d in range(D):
                            a_for[d] = p1 * pi_d[d]

                scales[s, p, b] = ll_untemp
        if b + 1 < n_bins:
            # Only the pilot copying weights use path tempering. The site
            # recursion above and the returned log increments are untempered.
            peak = -np.inf
            for p in range(pairs):
                ordered = first[p] * D + second[p]
                ll = inv_design[s, b] * (raw[s, ordered, b] + scales[s, p, b])
                if math.isfinite(ll) and ll > peak:
                    peak = ll
            if math.isfinite(peak):
                for p in range(pairs):
                    ordered = first[p] * D + second[p]
                    ll = inv_design[s, b] * (raw[s, ordered, b] + scales[s, p, b])
                    weights[p] *= math.exp(ll - peak) if math.isfinite(ll) else 0.0
            _transport(first, second, prior, resets[b], swap, weights, a_owns, a_fors, q_owns, rows, total)


@kernel(overloads=_FILTER_INPUTS, cache=True, parallel=True, nogil=True)
def _filter(
    stops, first, second, alt, codes, transition_own, law_own, kappa_own, r_ref, r_alt, loss_site,
    gl, cohort, miss, epsilon, allele_misread, survival, foreign_depth, bypass, initial, pi_d,
    bin_k0, bin_k1, sched_site, sched_run, run_chain, run_for, run_fa, run_fv, run_ff,
    scales, raw, inv_design, prior, resets, swap, entry_t, shift_h2, shift_h1, class_count,
):
    for task in prange(len(initial)):
        _filter_sample(
            np.int64(task), stops, first, second, alt, codes, transition_own, law_own, kappa_own, r_ref, r_alt,
            loss_site, gl, cohort, miss, epsilon, allele_misread, survival, foreign_depth, bypass, initial, pi_d,
            bin_k0, bin_k1, sched_site, sched_run, run_chain, run_for, run_fa, run_fv, run_ff,
            scales, raw, inv_design, prior, resets, swap, entry_t, shift_h2, shift_h1, class_count,
        )


def coherent_likelihood(tape, initial, raw, inv_design, prior, resets):
    """Untempered log corrections, float64[sample, triangular recipient pair, bin].

    The site tape and entry law come from read_operator.coherent_site_tables.
    A zero foreign-depth sample retains the same tape with zero foreign mass.
    raw contains the untempered scalar genotype log likelihoods [N, D², B].
    inv_design contains reciprocal path design effects [N, B]. prior is the
    initial copying destination law [D], distinct from the tape's donor prior.
    resets holds one copying reset probability per bin edge [B−1].
    """
    (
        starts, stops, first, second, alt, trans_own, law_own, chain_trans,
        kappa_own, r_ref, r_alt, loss_site, observed, gl, cohort, epsilon, allele_misread,
        survival, depth, bypass, pi_d, miss_arr,
    ) = tape
    samples, width = initial.shape
    pairs, n_bins = len(first), len(starts)
    if not samples or not pairs or not n_bins or np.all(bypass):
        return np.zeros((samples, pairs, n_bins), dtype=np.float64)

    n_own = width - 1
    minor = (n_own - 3) // 2
    swap = swap_classes(minor)
    # Add one donor molecule to the class of its allele's homologue.
    shift_h2 = np.arange(n_own, dtype=np.int64)
    shift_h1 = np.arange(n_own, dtype=np.int64)
    for j in range(minor):
        shift_h2[1 + j] += 1
        shift_h1[minor + 2 + j] += 1
    shift_h2[1 + minor] = 0
    shift_h1[2 * minor + 2] = 0

    scales = np.empty((samples, pairs, n_bins), dtype=np.float64)
    sched_counts = np.empty(samples, dtype=np.int64)
    run_counts = np.empty(samples, dtype=np.int64)
    with bounded_team(samples):
        _plan_coherent_runs(starts, stops, observed, bypass, sched_counts, run_counts)
    sched_offsets = np.zeros(samples, dtype=np.int64)
    run_offsets = np.zeros(samples, dtype=np.int64)
    if samples > 1:
        np.cumsum(sched_counts[:-1], out=sched_offsets[1:])
        np.cumsum(run_counts[:-1], out=run_offsets[1:])
    total_sched = int(sched_offsets[-1] + sched_counts[-1])
    total_runs = int(run_offsets[-1] + run_counts[-1])
    bin_k0 = np.empty((samples, n_bins), dtype=np.int64)
    bin_k1 = np.empty((samples, n_bins), dtype=np.int64)
    sched_site = np.empty(total_sched, dtype=np.int64)
    sched_run = np.empty(total_sched, dtype=np.int64)
    need_fown = total_runs > 0 and bool(np.any((depth > 0.0) & (~bypass)))
    run_chain = np.empty((total_runs, width, width), dtype=np.float64)
    run_for = np.empty((total_runs, 3), dtype=np.float64)
    run_fa = np.empty((total_runs if need_fown else 0, n_own, n_own), dtype=np.float64)
    run_fv = np.empty((total_runs if need_fown else 0, n_own), dtype=np.float64)
    run_ff = np.empty((total_runs if need_fown else 0, n_own, n_own), dtype=np.float64)
    with bounded_team(samples):
        _fill_coherent_runs(
            starts, stops, observed, bypass, trans_own, law_own, chain_trans, survival, depth,
            sched_offsets, run_offsets, bin_k0, bin_k1, sched_site, sched_run,
            run_chain, run_for, bool(need_fown), run_fa, run_fv, run_ff,
        )
    codes = _compact_codes(alt)
    with bounded_team(samples):
        _filter(
            stops, first, second, alt, codes, trans_own, law_own, kappa_own, r_ref, r_alt, loss_site,
            gl, cohort, miss_arr, float(epsilon), float(allele_misread), survival, depth, bypass,
            np.require(initial, dtype=np.float64, requirements=("C", "W")), pi_d,
            bin_k0, bin_k1, sched_site, sched_run, run_chain, run_for, run_fa, run_fv, run_ff,
            scales, np.require(raw, dtype=np.float64, requirements=("C", "W")),
            np.require(inv_design, dtype=np.float64, requirements=("C", "W")),
            np.require(prior, dtype=np.float64, requirements=("C", "W")),
            np.require(resets, dtype=np.float64, requirements=("C", "W")),
            swap, max(0, int(starts[0]) - 1), shift_h2, shift_h1, None if n_own == 5 else n_own,
        )
    return scales
