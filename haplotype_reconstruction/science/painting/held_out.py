"""Leave-one-site-out carriers of the painting's posterior (4.34; the site allele-loss estimator, refit fr09).

A sample carries founder pair {a, b} at a selected site j when the faithful-copy posterior mass of the unordered named
pair {a, b} (two singleton anchored classes) at j's bin, computed WITHOUT site j's evidence, reaches the painting's
release gate tau (PaintingParameters.minimum_release_posterior). With tau >= 1/2 such a pair is unique. The site's
own reads never decide who carries which founder there. The rule is the estimator's: the painting's own release
(the Viterbi tracks, switch intervals and direct-support gates, painting.release) is unchanged.

Held out conditional on the run's fitted inputs: the copying model, the design effects, the tempering corrections of
the read matrices (the D5P carry) and every other bin's emission are held at their full-data values (as the copying
model and the calibration are). Removing site j then changes only bin b's emission of each ordered track pair p:

    gamma_b^-j(p) is proportional to alpha_b(p) . M_b^-j(p) . beta_b(p) times exp(raw_b^-j(p)),

alpha_b(p) the class-resolved forward message entering bin b (after the copying transition), beta_b(p) the backward
message leaving it, M_b^-j(p) the bin's tempered read matrix with site j's factor set to one (its class transition
kept: an unobserved site) and raw_b^-j(p) the bin's tempered genotype-likelihood emission without site j's term. So
gamma_b^-j(p) = gamma_b(p) r_j(p) / sum_q gamma_b(q) r_j(q), with

    r_j(p) = exp(-w gl_j(p)) (A_j . S_j) / (A_j . (phi_j * S_j)),

A_j the forward vector after site j's class transition, S_j the backward vector after site j, phi_j site j's
tempered class factors of p's emission-label pair, gl_j the site's floored log genotype-likelihood term and w the
bin's tempering weight at the release strength (the confidence strength when it differs from the path's). Every
cell ends exact; pruning only skips work:

(a) a cell without reads and without an informative genotype likelihood at j has nothing to remove: r_j = 1;
(b) by the mediant inequality r_j(p) lies between exp(-w gl_j) / max_c phi_j(c) and exp(-w gl_j) / min_c phi_j(c)
    for every boundary class law, so with R_j the log range of the site's total factor over its present allele-code
    rows and classes the held-out mass of the best named pair M lies in [M / (M + (1 - M) e^R), M / (M + (1 - M)
    e^-R)]; a cell whose interval lies on one side of tau keeps the full-data decision;
(c) every other cell is computed exactly: within-bin walks for the track pairs in decreasing full-data mass until
    the bounds of the rest cannot change the decision.

The genotype-likelihood route (read_classes = 1) has no classes: r_j(p) = exp(-w gl_j(p)) depends only on p's
emission-label pair, so the emission-label masses give every cell exactly (held_out_gl_carriers).
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange, types

from ...core.kernels import kernel
from .read_operator import ALLELE_FACTOR_ROWS, apply_bin
from .read_chain import _sum_stage_classes, _transposed_sum_classes

__all__ = ["held_out_read_kernel", "held_out_gl_carriers", "NOT_CANDIDATE", "CERTIFIED", "EXACT"]

# Per-cell route (diagnostic): no evidence to remove, decided by the mediant bound, computed exactly.
NOT_CANDIDATE, CERTIFIED, EXACT = 0, 1, 2

_I1 = types.Array(types.int64, 1, "C")
_I1R = types.Array(types.int64, 1, "C", readonly=True)
_I2 = types.Array(types.int64, 2, "C")
_B1 = types.Array(types.boolean, 1, "C")
_B2 = types.Array(types.boolean, 2, "C")
_F1 = types.Array(types.float64, 1, "C")
_F2 = types.Array(types.float64, 2, "C")
_F3 = types.Array(types.float64, 3, "C")
_F4 = types.Array(types.float64, 4, "C")
_M5 = types.Array(types.float32, 5, "C")
_F = types.float64


@kernel(overloads=((_F2, types.int64, types.int64, types.int64, types.boolean, _F3, types.int64, types.int64,
                    _F),), cache=True, inline="always", nogil=True)
def _gl_term(alt, x, y, t, repeated, mixed, sample, site, log_floor):
    """The floored log genotype-likelihood probability of site ``t`` (mixed row mixed[sample, site]) under the
    genotype law of labels (x, y) (alt rows: the labels' ALT probabilities, BACKGROUND last): the per-site term of
    painting.emissions._pair_bin_score without its pair-independent uniform offset."""
    first_q = alt[x, t]
    second_q = alt[y, t]
    if repeated:
        p0, p1, p2 = 1.0 - first_q, 0.0, first_q
    else:
        p0 = (1.0 - first_q) * (1.0 - second_q)
        p2 = first_q * second_q
        p1 = 1.0 - p0 - p2
    probability = mixed[sample, site, 0] * p0 + mixed[sample, site, 1] * p1 + mixed[sample, site, 2] * p2
    floor_probability = math.exp(log_floor)
    if probability < floor_probability:
        probability = floor_probability
    return math.log(probability)


@kernel(overloads=((_I2, _F2, types.int64, types.int64, types.int64, types.int64),), cache=True, inline="always",
        nogil=True)
def _factor_row(codes, alt, x, y, t, unordered):
    """The tape's factor row of labels (x, y) at site t (painting.read_operator._walk's table)."""
    if codes.size == 0:
        return unordered
    first_code = codes[t, x]
    if x == y and x < alt.shape[0] - 1 and first_code == 2:
        return ALLELE_FACTOR_ROWS - 1
    return 4 * first_code + codes[t, y]


_HELD_SIGNATURE = (
    _F3, _M5, _F3, _I1, _B1, _I1, _F2, _I1R, _I1R, _I1R, _I1, _F1, _F3, _F3, _F, _B1, types.boolean, types.boolean,
    types.boolean,
    # held-out inputs: tape bins, unordered label pairs, codes, alt rows, class operators, untempered factors, bypass,
    # weights at the release strength, mixed genotype likelihoods, candidate cells, named labels, gate, floor
    _I1, _I1, _I1, _I1, _I2, _F2, _F4, _F4, _B1, _F2, _F3, _B2, _B1, _F, _F, types.boolean,
)


@kernel(overloads=(_HELD_SIGNATURE,), cache=True, parallel=True, nogil=True)
def _held_out_read_kernel(emissions, read, read_log, pair_unordered, pair_swap, perm, read_init, labels, fids,
                          error_of, capable, initial, transition, fidelity_edges, share, eligible, want_masses,
                          emission_masses, label_masses, starts, stops, first_label, second_label, codes, alt,
                          tape_transition, factors, bypass, weight, mixed, candidate, named, tau, log_floor,
                          complete):
    """The read-state forward-backward of painting.read_chain._read_chain_kernel without its copying statistics
    (the same arithmetic in the same order, so the same masses: faithful, label and emission pair masses [N, P', B])
    and, per sample and selected site, the held-out carrier (module docstring): (masses, first [N, L] int64 founder
    pair's lower state or -1, second [N, L], route [N, L] int8, mass [N, L] float64 the held-out mass of the carrier
    pair (its lower bound when certified as a carrier by (b); its upper bound when certified as a non-carrier by (b);
    the best pair's when no carrier is released by an exact computation; nan when not a candidate)). ``complete``
    (checks only): an exact cell processes every track pair, so its mass is the exact held-out mass of the decided pair
    (of the best named pair when none is released)."""
    n_samples, n_pairs, n_bins = emissions.shape
    n = len(labels)
    n_labels = len(capable)
    n_classes = read_init.shape[1]
    n_sites = candidate.shape[1]
    faithful_mass = np.zeros(
        (n_samples if want_masses or emission_masses else 0,
         n_labels * n_labels * (int(want_masses) + int(label_masses) + int(emission_masses)), n_bins)
    )
    carrier_first = np.full((n_samples, n_sites), -1, dtype=np.int64)
    carrier_second = np.full((n_samples, n_sites), -1, dtype=np.int64)
    route = np.zeros((n_samples, n_sites), dtype=np.int8)
    held_mass = np.full((n_samples, n_sites), np.nan)
    estat = np.empty(2)
    estat[0] = 1.0 - share
    estat[1] = share
    n_edges = transition.shape[0]
    efids = np.empty((n_edges, 2, 2))
    stays, moves = np.empty((n_edges, n_labels)), np.empty((n_edges, n_labels))
    for edge in range(n_edges):
        for label in range(n_labels):
            stays[edge, label] = transition[edge, 0, label]
            moves[edge, label] = transition[edge, 1, label]
        for i in range(2):
            for j in range(2):
                efids[edge, i, j] = fidelity_edges[edge, i, j]
    # the faithful ordered track pairs of every unordered named label pair (a, b), a <= b
    named_count = 0
    for a in range(n_labels):
        for b in range(a, n_labels):
            if named[a] and named[b]:
                named_count += 1
    named_first = np.empty(named_count, dtype=np.int64)
    named_second = np.empty(named_count, dtype=np.int64)
    k = 0
    for a in range(n_labels):
        for b in range(a, n_labels):
            if named[a] and named[b]:
                named_first[k] = a
                named_second[k] = b
                k += 1
    pair_named = np.full(n_pairs, -1, dtype=np.int64)
    named_counts = np.zeros(named_count, dtype=np.int64)
    for p in range(n_pairs):
        t1, t2 = p // n, p % n
        if fids[t1] == 0 and fids[t2] == 0:
            a, b = min(labels[t1], labels[t2]), max(labels[t1], labels[t2])
            for q in range(named_count):
                if named_first[q] == a and named_second[q] == b:
                    pair_named[p] = q
                    named_counts[q] += 1
    named_offsets = np.zeros(named_count + 1, dtype=np.int64)
    for q in range(named_count):
        named_offsets[q + 1] = named_offsets[q] + named_counts[q]
    named_members = np.empty(named_offsets[named_count], dtype=np.int64)
    named_cursor = named_offsets[:-1].copy()
    for p in range(n_pairs):
        q = pair_named[p]
        if q >= 0:
            named_members[named_cursor[q]] = p
            named_cursor[q] += 1
    for sample in prange(n_samples):
        if not eligible[sample]:
            continue
        forward = np.empty((n_bins, n_pairs, n_classes))
        entering = np.empty((n_bins, n_pairs, n_classes))
        pre = np.empty((n_pairs, n_classes))
        logs = np.empty(n_pairs)
        transfer_work = np.empty((4, n_classes))
        forward_flat = forward.reshape(forward.size)
        pre_flat = pre.reshape(pre.size)
        stage_flat = np.empty(n * n * n_classes)
        class_total = np.empty(n_classes)
        class_label = np.empty((n_labels, n_classes))
        class_out = np.empty(n * n_classes)
        no_offset = np.int64(0)
        top = -np.inf
        for p in range(n_pairs):
            u = pair_unordered[p]
            apply_bin(read, sample, u, 0, pair_swap[p], perm, read_init[sample], forward[0, p], transfer_work, False)
            for c in range(n_classes):
                entering[0, p, c] = read_init[sample, c]
            logs[p] = emissions[sample, p, 0] + read_log[sample, u, 0] + initial[p // n] + initial[p % n]
            top = max(top, logs[p])
        scale = 0.0
        for p in range(n_pairs):
            weight_p = math.exp(logs[p] - top)
            for j in range(n_classes):
                forward[0, p, j] *= weight_p
                scale += forward[0, p, j]
        for p in range(n_pairs):
            for j in range(n_classes):
                forward[0, p, j] /= scale
        for bin_index in range(1, n_bins):
            stay, move = stays[bin_index - 1], moves[bin_index - 1]
            efid = efids[bin_index - 1]
            previous = (bin_index - 1) * n_pairs * n_classes
            for y2 in range(n):
                _sum_stage_classes(forward_flat, previous + y2 * n_classes, n * n_classes, stage_flat,
                                   y2 * n * n_classes, labels, fids, error_of, capable, stay, move, efid, estat,
                                   class_total, class_label)
            for z1 in range(n):
                _sum_stage_classes(stage_flat, z1 * n_classes, n * n_classes, pre_flat, z1 * n * n_classes, labels,
                                   fids, error_of, capable, stay, move, efid, estat, class_total, class_label)
            top = -np.inf
            for p in range(n_pairs):
                u = pair_unordered[p]
                for c in range(n_classes):
                    entering[bin_index, p, c] = pre[p, c]
                apply_bin(read, sample, u, bin_index, pair_swap[p], perm, pre[p], forward[bin_index, p],
                          transfer_work, False)
                logs[p] = emissions[sample, p, bin_index] + read_log[sample, u, bin_index]
                top = max(top, logs[p])
            scale = 0.0
            for p in range(n_pairs):
                weight_p = math.exp(logs[p] - top)
                for j in range(n_classes):
                    forward[bin_index, p, j] *= weight_p
                    scale += forward[bin_index, p, j]
            for p in range(n_pairs):
                for j in range(n_classes):
                    forward[bin_index, p, j] /= scale
        backward = np.ones((n_pairs, n_classes))
        new_backward = np.empty((n_pairs, n_classes))
        weight_c = np.empty((n_pairs, n_classes))
        weight_flat = weight_c.reshape(weight_c.size)
        mass_of = np.empty(n_pairs)
        # held-out work arrays
        named_mass = np.empty(named_count)
        order = np.empty(n_pairs, dtype=np.int64)
        rank_of = np.empty(n_pairs, dtype=np.int64)
        active_class = np.zeros(n_classes, dtype=np.bool_)
        longest = 0
        for b in range(n_bins):
            longest = max(longest, stops[b] - starts[b])
        along = np.empty((longest, n_classes))
        after = np.empty((longest, n_classes))
        vector = np.empty(n_classes)
        moved = np.empty(n_classes)
        phi = np.empty((longest, n_classes))
        exact_sites = np.empty(longest, dtype=np.int64)
        high_open = np.zeros((longest, n_pairs), dtype=np.bool_)
        row_seen = np.zeros(ALLELE_FACTOR_ROWS, dtype=np.bool_)
        ex_total = np.empty(longest)
        ex_named = np.empty((longest, named_count))
        rem_lo_total = np.empty((longest, n_pairs))
        rem_hi_total = np.empty((longest, n_pairs))
        rem_open_total = np.empty((longest, n_pairs), dtype=np.int64)
        exact_ratio = np.empty((longest, n_pairs))
        low_ratio = np.empty((longest, n_pairs))
        high_ratio = np.empty((longest, n_pairs))
        for bin_index in range(n_bins - 1, -1, -1):
            total = 0.0
            for p in range(n_pairs):
                acc = 0.0
                for c in range(n_classes):
                    acc += forward[bin_index, p, c] * backward[p, c]
                mass_of[p] = acc
                total += acc
            if want_masses or emission_masses:
                for p in range(n_pairs):
                    mass = mass_of[p] / total
                    first, second = p // n, p % n
                    pair = labels[first] * n_labels + labels[second]
                    if want_masses and fids[first] == 0 and fids[second] == 0:
                        faithful_mass[sample, pair, bin_index] += mass
                    if label_masses:
                        faithful_mass[sample, n_labels * n_labels + pair, bin_index] += mass
                    if emission_masses:
                        i = n_labels - 1 if fids[first] else labels[first]
                        j = n_labels - 1 if fids[second] else labels[second]
                        offset = n_labels * n_labels * (int(want_masses) + int(label_masses))
                        faithful_mass[sample, offset + i * n_labels + j, bin_index] += mass
            # ---- held-out carriers of the bin's selected sites (module docstring) ----
            for q in range(named_count):
                named_mass[q] = 0.0
            for p in range(n_pairs):
                if pair_named[p] >= 0:
                    named_mass[pair_named[p]] += mass_of[p] / total
            best, best_mass = -1, -1.0
            for q in range(named_count):
                if named_mass[q] > best_mass:
                    best, best_mass = q, named_mass[q]
            w = weight[sample, bin_index]
            start_b, stop_b = starts[bin_index], stops[bin_index]
            if not bypass[sample]:
                for c in range(n_classes):
                    seen_c = False
                    for p in range(n_pairs):
                        if entering[bin_index, p, perm[c] if pair_swap[p] else c] > 0.0:
                            seen_c = True
                            break
                    active_class[c] = seen_c
                # forward reachability through bin transitions (ignores diagonal self-loops on unreachable classes)
                for t_c in range(start_b, stop_b):
                    for i_c in range(n_classes):
                        if active_class[i_c]:
                            for c in range(n_classes):
                                if not active_class[c] and tape_transition[t_c, sample, i_c, c] > 0.0:
                                    active_class[c] = True
            n_exact = 0
            for t in range(start_b, stop_b):
                if not candidate[sample, t]:
                    if best >= 0 and best_mass >= tau:
                        carrier_first[sample, t] = named_first[best]
                        carrier_second[sample, t] = named_second[best]
                    continue
                # (b): the log range of the site's total factor over its present rows and reachable classes
                low, high = np.inf, -np.inf
                for r in range(ALLELE_FACTOR_ROWS):
                    row_seen[r] = False
                for u in range(len(first_label)):
                    x, y = first_label[u], second_label[u]
                    row = _factor_row(codes, alt, x, y, t, u)
                    if codes.size and row_seen[row]:
                        continue
                    if codes.size:
                        row_seen[row] = True
                    repeated = x == y and x < alt.shape[0] - 1
                    g = w * _gl_term(alt, x, y, t, repeated, mixed, sample, t, log_floor)
                    if bypass[sample]:
                        low, high = min(low, g), max(high, g)
                        continue
                    for c in range(n_classes):
                        if not active_class[c]:
                            continue
                        f = factors[sample, t, row, c]
                        value = g + w * math.log(f) if f > 0.0 else -np.inf
                        low, high = min(low, value), max(high, value)
                spread = high - low
                certified = False
                if best >= 0 and math.isfinite(spread):
                    m = best_mass
                    lower = m / (m + (1.0 - m) * math.exp(spread)) if m > 0.0 else 0.0
                    upper = m / (m + (1.0 - m) * math.exp(-spread)) if m < 1.0 else 1.0
                    if lower >= tau:
                        carrier_first[sample, t] = named_first[best]
                        carrier_second[sample, t] = named_second[best]
                        held_mass[sample, t] = lower
                        route[sample, t] = 1
                        certified = True
                    elif upper < tau:
                        held_mass[sample, t] = upper
                        route[sample, t] = 1
                        certified = True
                elif best < 0:
                    route[sample, t] = 1
                    certified = True
                if not certified:
                    exact_sites[n_exact] = t
                    n_exact += 1
            if n_exact > 0:
                # (c): per-pair ratio bounds, then exact walks in decreasing full-data mass
                for e in range(n_exact):
                    t = exact_sites[e]
                    for p in range(n_pairs):
                        u = pair_unordered[p]
                        x, y = first_label[u], second_label[u]
                        repeated = x == y and x < alt.shape[0] - 1
                        g = w * _gl_term(alt, x, y, t, repeated, mixed, sample, t, log_floor)
                        high_open[e, p] = False
                        if bypass[sample]:
                            low_ratio[e, p] = math.exp(-g)
                            high_ratio[e, p] = math.exp(-g)
                        else:
                            row = _factor_row(codes, alt, x, y, t, u)
                            fmin, fmax = np.inf, 0.0
                            for c in range(n_classes):
                                if not active_class[c]:
                                    continue
                                f = factors[sample, t, row, c]
                                f = f ** w if w != 1.0 else f
                                fmin, fmax = min(fmin, f), max(fmax, f)
                            # a zero reachable class factor leaves the ratio unbounded above: counted apart (high_open)
                            low_ratio[e, p] = math.exp(-g) / fmax if fmax > 0.0 else 0.0
                            high_ratio[e, p] = math.exp(-g) / fmin if fmin > 0.0 else 0.0
                            high_open[e, p] = not fmin > 0.0
                        exact_ratio[e, p] = np.nan
                for p in range(n_pairs):
                    order[p] = p
                # insertion order by decreasing mass (stable: lower index first on ties)
                for i in range(1, n_pairs):
                    key = order[i]
                    j = i - 1
                    while j >= 0 and mass_of[order[j]] < mass_of[key]:
                        order[j + 1] = order[j]
                        j -= 1
                    order[j + 1] = key
                for r_i in range(n_pairs):
                    rank_of[order[r_i]] = r_i
                # backward non-negative suffix sums over unevaluated pairs (r > rank): zero subtraction cancellation
                for e in range(n_exact):
                    ex_total[e] = 0.0
                    for qq in range(named_count):
                        ex_named[e, qq] = 0.0
                    acc_lo, acc_hi, acc_open = 0.0, 0.0, 0
                    for r_i in range(n_pairs - 1, -1, -1):
                        rem_lo_total[e, r_i] = acc_lo
                        rem_hi_total[e, r_i] = acc_hi
                        rem_open_total[e, r_i] = acc_open
                        p_r = order[r_i]
                        m_r = mass_of[p_r] / total
                        if m_r > 0.0:
                            acc_lo += m_r * low_ratio[e, p_r]
                            acc_hi += m_r * high_ratio[e, p_r]
                            acc_open += int(high_open[e, p_r])
                start, stop = start_b, stop_b
                decided = np.zeros(n_exact, dtype=np.bool_)
                remaining = n_exact
                eps_guard = 8.0 * 2.220446049250313e-16
                for rank in range(n_pairs):
                    p = order[rank]
                    if mass_of[p] <= 0.0:
                        for e in range(n_exact):
                            exact_ratio[e, p] = 0.0
                    elif bypass[sample]:
                        for e in range(n_exact):
                            exact_ratio[e, p] = low_ratio[e, p]
                    else:
                        u = pair_unordered[p]
                        x, y = first_label[u], second_label[u]
                        swap = pair_swap[p]
                        for c in range(n_classes):
                            vector[c] = entering[bin_index, p, perm[c] if swap else c]
                        # forward walk: along[t - start] = the vector after site t's class transition
                        for t in range(start, stop):
                            row = _factor_row(codes, alt, x, y, t, u)
                            top_value = 0.0
                            for jj in range(n_classes):
                                value = 0.0
                                for ii in range(n_classes):
                                    value += vector[ii] * tape_transition[t, sample, ii, jj]
                                along[t - start, jj] = value
                                f = factors[sample, t, row, jj]
                                phi[t - start, jj] = f ** w if w != 1.0 else f
                                moved[jj] = value * phi[t - start, jj]
                                top_value = max(top_value, moved[jj])
                            for jj in range(n_classes):
                                vector[jj] = moved[jj] / top_value if top_value > 0.0 else 0.0
                        # backward walk: after[t - start] = the vector after site t
                        for c in range(n_classes):
                            after[stop - 1 - start, c] = backward[p, perm[c] if swap else c]
                        for t in range(stop - 2, start - 1, -1):
                            top_value = 0.0
                            for ii in range(n_classes):
                                value = 0.0
                                for jj in range(n_classes):
                                    value += tape_transition[t + 1, sample, ii, jj] * phi[t + 1 - start, jj] * \
                                        after[t + 1 - start, jj]
                                moved[ii] = value
                                top_value = max(top_value, value)
                            for ii in range(n_classes):
                                after[t - start, ii] = moved[ii] / top_value if top_value > 0.0 else 0.0
                        for e in range(n_exact):
                            t = exact_sites[e]
                            hidden, full = 0.0, 0.0
                            for c in range(n_classes):
                                hidden += along[t - start, c] * after[t - start, c]
                                full += along[t - start, c] * phi[t - start, c] * after[t - start, c]
                            repeated = x == y and x < alt.shape[0] - 1
                            g = w * _gl_term(alt, x, y, t, repeated, mixed, sample, t, log_floor)
                            if full > 0.0:
                                exact_ratio[e, p] = math.exp(-g) * hidden / full
                            elif hidden > 0.0:
                                exact_ratio[e, p] = np.inf
                            else:
                                exact_ratio[e, p] = 0.0
                    # update the exact sums with pair p's exact ratios, then decide every undecided site with the
                    # exact ratios so far and the non-negative suffix bounds of the rest
                    m = mass_of[p] / total
                    q = pair_named[p]
                    if m > 0.0:
                        for e in range(n_exact):
                            r = exact_ratio[e, p]
                            ex_total[e] += m * r
                            if q >= 0:
                                ex_named[e, q] += m * r
                    last = rank == n_pairs - 1
                    if complete and not last:
                        continue
                    for e in range(n_exact):
                        if decided[e]:
                            continue
                        carrier, carrier_low, any_open, best_up = -1, 0.0, False, 0.0
                        t_lo = rem_lo_total[e, rank]
                        t_hi = rem_hi_total[e, rank]
                        t_open = rem_open_total[e, rank]
                        for qq in range(named_count):
                            if last:
                                lower = (ex_named[e, qq] / ex_total[e]
                                         if ex_total[e] > 0.0 and math.isfinite(ex_total[e]) else 0.0)
                                upper = lower
                            else:
                                in_lo, in_hi, in_open = 0.0, 0.0, 0
                                for idx in range(named_offsets[qq], named_offsets[qq + 1]):
                                    p_m = named_members[idx]
                                    if rank_of[p_m] > rank:
                                        m_m = mass_of[p_m] / total
                                        if m_m > 0.0:
                                            in_lo += m_m * low_ratio[e, p_m]
                                            in_hi += m_m * high_ratio[e, p_m]
                                            in_open += int(high_open[e, p_m])
                                if in_hi <= 0.5 * t_hi:
                                    out_hi = (t_hi - in_hi) * (1.0 + eps_guard)
                                else:
                                    out_hi = 0.0
                                    for r_i in range(rank + 1, n_pairs):
                                        p_r = order[r_i]
                                        if pair_named[p_r] != qq:
                                            m_r = mass_of[p_r] / total
                                            if m_r > 0.0:
                                                out_hi += m_r * high_ratio[e, p_r]
                                if in_lo <= 0.5 * t_lo:
                                    out_lo = max((t_lo - in_lo) * (1.0 - eps_guard), 0.0)
                                else:
                                    out_lo = 0.0
                                    for r_i in range(rank + 1, n_pairs):
                                        p_r = order[r_i]
                                        if pair_named[p_r] != qq:
                                            m_r = mass_of[p_r] / total
                                            if m_r > 0.0:
                                                out_lo += m_r * low_ratio[e, p_r]
                                inside_lo = ex_named[e, qq] + in_lo
                                inside_hi = ex_named[e, qq] + in_hi
                                denominator_lo = ex_total[e] + in_lo + out_hi
                                denominator_hi = ex_total[e] + in_hi + out_lo
                                lower = (inside_lo / denominator_lo
                                         if denominator_lo > 0.0 and math.isfinite(denominator_lo) else 0.0)
                                upper = (inside_hi / denominator_hi
                                         if denominator_hi > 0.0 and math.isfinite(denominator_hi) else 1.0)
                                if t_open - in_open > 0:
                                    lower = 0.0                  # an unbounded pair outside the pair
                                if in_open > 0:
                                    upper = 1.0                  # an unbounded pair inside it
                            if lower >= tau and (carrier < 0 or lower > carrier_low):
                                carrier, carrier_low = qq, lower
                            if upper >= tau and lower < tau:
                                any_open = True
                            best_up = max(best_up, upper)
                        t = exact_sites[e]
                        if carrier >= 0 and (last or carrier_low > 0.5 or not any_open):
                            carrier_first[sample, t] = named_first[carrier]
                            carrier_second[sample, t] = named_second[carrier]
                            held_mass[sample, t] = carrier_low
                            route[sample, t] = 2
                            decided[e] = True
                            remaining -= 1
                        elif not any_open and carrier < 0:
                            held_mass[sample, t] = best_up             # exact when every pair is processed
                            route[sample, t] = 2
                            decided[e] = True
                            remaining -= 1
                    if remaining == 0:
                        break
            if bin_index == 0:
                continue
            edge = bin_index - 1
            stay, move = stays[edge], moves[edge]
            efid = efids[edge]
            top = -np.inf
            for p in range(n_pairs):
                u = pair_unordered[p]
                apply_bin(read, sample, u, bin_index, pair_swap[p], perm, backward[p], weight_c[p], transfer_work,
                          True)
                logs[p] = emissions[sample, p, bin_index] + read_log[sample, u, bin_index]
                top = max(top, logs[p])
            for p in range(n_pairs):
                e_value = math.exp(logs[p] - top)
                for c in range(n_classes):
                    weight_c[p, c] *= e_value
            for z1 in range(n):
                _transposed_sum_classes(weight_flat, z1 * n * n_classes, n_classes, stage_flat, z1 * n * n_classes,
                                        labels, fids, error_of, capable, stay, move, efid, estat, class_total,
                                        class_label)
            for y2 in range(n):
                _transposed_sum_classes(stage_flat, y2 * n_classes, n * n_classes, class_out, no_offset,
                                        labels, fids, error_of, capable, stay, move, efid, estat, class_total,
                                        class_label)
                for y1 in range(n):
                    for c in range(n_classes):
                        new_backward[y1 * n + y2, c] = class_out[y1 * n_classes + c]
            scale = 0.0
            for p in range(n_pairs):
                for c in range(n_classes):
                    scale += new_backward[p, c]
            for p in range(n_pairs):
                for c in range(n_classes):
                    backward[p, c] = new_backward[p, c] / scale
    return faithful_mass, carrier_first, carrier_second, route, held_mass


def held_out_read_kernel(*args):
    """_held_out_read_kernel (module docstring)."""
    return _held_out_read_kernel(*args)


@kernel(overloads=(
    (_F3, _F2, _F3, _F2, _B2, _B1, _I1, _I1, _B1, _F, _F),
    (_F3, _F2, _F3, _F2, _B2, _B1, _I1R, _I1R, _B1, _F, _F),
), cache=True, parallel=True, nogil=True)
def _held_out_gl_kernel(emission_mass, alt, mixed, weight, candidate, eligible, starts, stops, named, tau, log_floor):
    """The genotype-likelihood route (read_classes = 1): per sample and selected site the held-out carrier from the
    emission-label pair masses emission_mass [N, S*S, B] (exact: r_j depends only on the emission-label pair)."""
    n_samples, _, n_bins = emission_mass.shape
    n_labels = alt.shape[0]
    n_sites = candidate.shape[1]
    carrier_first = np.full((n_samples, n_sites), -1, dtype=np.int64)
    carrier_second = np.full((n_samples, n_sites), -1, dtype=np.int64)
    route = np.zeros((n_samples, n_sites), dtype=np.int8)
    held_mass = np.full((n_samples, n_sites), np.nan)
    for task in prange(n_samples * n_bins):
        sample, b = task // n_bins, task % n_bins
        if not eligible[sample]:
            continue
        w = weight[sample, b]
        best, best_mass = -1, -1.0
        best_a, best_b = -1, -1
        for a in range(n_labels):
            for c in range(a, n_labels):
                if named[a] and named[c]:
                    m = emission_mass[sample, a * n_labels + c, b]
                    if c != a:
                        m += emission_mass[sample, c * n_labels + a, b]
                    if m > best_mass:
                        best_mass, best_a, best_b = m, a, c
        for t in range(starts[b], stops[b]):
            if not candidate[sample, t]:
                if best_a >= 0 and best_mass >= tau:
                    carrier_first[sample, t] = best_a
                    carrier_second[sample, t] = best_b
                continue
            total = 0.0
            for x in range(n_labels):
                for y in range(n_labels):
                    m = emission_mass[sample, x * n_labels + y, b]
                    if m > 0.0:
                        repeated = x == y and x < n_labels - 1
                        total += m * math.exp(-w * _gl_term(alt, x, y, t, repeated, mixed, sample, t, log_floor))
            winner, winner_mass = -1, 0.0
            top_a, top_b = -1, -1
            for a in range(n_labels):
                for c in range(a, n_labels):
                    if named[a] and named[c]:
                        repeated = a == c and a < n_labels - 1
                        r = math.exp(-w * _gl_term(alt, a, c, t, repeated, mixed, sample, t, log_floor))
                        m = emission_mass[sample, a * n_labels + c, b] * r
                        if c != a:
                            m += emission_mass[sample, c * n_labels + a, b] * r
                        m /= total
                        if m > winner_mass:
                            winner_mass, top_a, top_b = m, a, c
            held_mass[sample, t] = winner_mass
            route[sample, t] = 2
            if winner_mass >= tau:
                carrier_first[sample, t] = top_a
                carrier_second[sample, t] = top_b
    return carrier_first, carrier_second, route, held_mass


def held_out_gl_carriers(emission_mass, alt, mixed, weight, candidate, eligible, starts, stops, named, tau,
                         log_floor):
    """_held_out_gl_kernel (module docstring)."""
    return _held_out_gl_kernel(np.ascontiguousarray(emission_mass, dtype=np.float64),
                               np.ascontiguousarray(alt, dtype=np.float64), np.ascontiguousarray(mixed, dtype=np.float64),
                               np.ascontiguousarray(weight, dtype=np.float64),
                               np.ascontiguousarray(candidate, dtype=np.bool_), np.ascontiguousarray(eligible, dtype=np.bool_),
                               np.ascontiguousarray(starts, dtype=np.int64), np.ascontiguousarray(stops, dtype=np.int64),
                               np.ascontiguousarray(named, dtype=np.bool_), float(tau), float(log_floor))
