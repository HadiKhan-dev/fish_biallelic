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
_I8_2 = types.Array(types.int8, 2, "C")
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


@kernel(overloads=((_F1, _I1, _I1),), cache=True, nogil=True)
def _stable_argsort_desc(values, order, scratch):
    """Stable descending argsort of ``values`` into ``order`` (lower original index first on ties), O(P log P) time."""
    n = len(values)
    for i in range(n):
        order[i] = i
    if n <= 1:
        return
    run = 16
    for start in range(0, n, run):
        stop = min(start + run, n)
        for i in range(start + 1, stop):
            key = order[i]
            val = values[key]
            j = i - 1
            while j >= start and values[order[j]] < val:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = key
    src = order
    dst = scratch
    flipped = False
    width = run
    while width < n:
        for left in range(0, n, 2 * width):
            mid = min(left + width, n)
            right = min(left + 2 * width, n)
            if mid >= right or not (values[src[mid - 1]] < values[src[mid]]):
                for k in range(left, right):
                    dst[k] = src[k]
                continue
            i = left
            j = mid
            k = left
            while i < mid and j < right:
                if not (values[src[i]] < values[src[j]]):
                    dst[k] = src[i]
                    i += 1
                else:
                    dst[k] = src[j]
                    j += 1
                k += 1
            while i < mid:
                dst[k] = src[i]
                i += 1
                k += 1
            while j < right:
                dst[k] = src[j]
                j += 1
                k += 1
        src, dst = dst, src
        flipped = not flipped
        width *= 2
    if flipped:
        for i in range(n):
            order[i] = src[i]


@kernel(overloads=((_F2, types.int64, types.int64, types.int64),), cache=True, inline="always", nogil=True)
def _tree_sum_except(tree, row, s_tree, leaf):
    """Non-negative sum of all leaves in ``tree[row]`` except ``leaf`` with zero subtraction."""
    acc = 0.0
    node = s_tree + leaf
    while node > 1:
        acc += tree[row, node ^ 1]
        node >>= 1
    return acc


@kernel(overloads=((_F2, types.int64, types.int64, types.int64, _F),), cache=True, inline="always", nogil=True)
def _tree_update_sum(tree, row, s_tree, leaf, value):
    """Update leaf ``leaf`` of a sum segment tree row and recompute ancestors."""
    node = s_tree + leaf
    tree[row, node] = value
    node >>= 1
    while node >= 1:
        lc = node << 1
        tree[row, node] = tree[row, lc] + tree[row, lc + 1]
        node >>= 1


@kernel(overloads=((_F2, types.int64, types.int64, types.int64, _F),), cache=True, inline="always", nogil=True)
def _tree_update_max(tree, row, s_tree, leaf, value):
    """Update leaf ``leaf`` of a max segment tree row and recompute ancestors."""
    node = s_tree + leaf
    tree[row, node] = value
    node >>= 1
    while node >= 1:
        lc = node << 1
        lv = tree[row, lc]
        rv = tree[row, lc + 1]
        tree[row, node] = lv if lv >= rv else rv
        node >>= 1


_HELD_SAMPLE_SIGNATURE = (
    types.int64, _F3, _M5, _F3, _I1, _B1, _I1, _F2, _I1R, _I1R, _I1R, _I1, _F1,
    types.boolean, types.boolean, types.boolean,
    _I1, _I1, _I1, _I1, _I2, _F2, _F4, _F4, _B1, _F2, _F3, _B2, _F, _F, types.boolean,
    _F1, _F3, _F2, _F2, types.int64, _I1, _I1, _I1, _I1, _I1, types.int64,
    _F3, _I2, _I2, _I8_2, _F2,
)


@kernel(overloads=(_HELD_SAMPLE_SIGNATURE,), cache=True, nogil=True)
def _held_out_read_sample(
    sample, emissions, read, read_log, pair_unordered, pair_swap, perm, read_init, labels, fids,
    error_of, capable, initial, want_masses, emission_masses, label_masses,
    starts, stops, first_label, second_label, codes, alt, tape_transition, factors, bypass,
    weight, mixed, candidate, tau, log_floor, complete,
    estat, efids, stays, moves, named_count, named_first, named_second, pair_named, named_offsets,
    named_members, s_tree, faithful_mass, carrier_first, carrier_second, route, held_mass,
):
    """Per-sample P1 single-history forward/backward pass and P2 O(K^2 log K) held-out carrier certification."""
    _, n_pairs, n_bins = emissions.shape
    n = len(labels)
    n_labels = len(capable)
    n_classes = read_init.shape[1]
    entering = np.empty((n_bins, n_pairs, n_classes))
    cur_forward = np.empty((n_pairs, n_classes))
    logs = np.empty(n_pairs)
    transfer_work = np.empty((4, n_classes))
    entering_flat = entering.reshape(entering.size)
    cur_forward_flat = cur_forward.reshape(cur_forward.size)
    stage_flat = np.empty(n * n * n_classes)
    class_total = np.empty(n_classes)
    class_label = np.empty((n_labels, n_classes))
    class_out = np.empty(n * n_classes)
    no_offset = np.int64(0)
    for p in range(n_pairs):
        for c in range(n_classes):
            entering[0, p, c] = read_init[sample, c]
    if n_bins > 1:
        top = -np.inf
        for p in range(n_pairs):
            u = pair_unordered[p]
            apply_bin(read, sample, u, 0, pair_swap[p], perm, read_init[sample], cur_forward[p], transfer_work, False)
            lg = emissions[sample, p, 0] + read_log[sample, u, 0] + initial[p // n] + initial[p % n]
            logs[p] = lg
            row_sum = 0.0
            for j in range(n_classes):
                row_sum += cur_forward[p, j]
            if row_sum > 0.0 and lg > top:
                top = lg
        scale = 0.0
        has_top = math.isfinite(top)
        for p in range(n_pairs):
            if has_top and logs[p] <= top:
                weight_p = math.exp(logs[p] - top)
                for j in range(n_classes):
                    cur_forward[p, j] *= weight_p
                    scale += cur_forward[p, j]
            else:
                for j in range(n_classes):
                    cur_forward[p, j] = 0.0
        if scale > 0.0:
            for p in range(n_pairs):
                for j in range(n_classes):
                    cur_forward[p, j] /= scale
    for bin_index in range(1, n_bins):
        stay, move = stays[bin_index - 1], moves[bin_index - 1]
        efid = efids[bin_index - 1]
        for y2 in range(n):
            _sum_stage_classes(cur_forward_flat, y2 * n_classes, n * n_classes, stage_flat,
                               y2 * n * n_classes, labels, fids, error_of, capable, stay, move, efid, estat,
                               class_total, class_label)
        bin_offset = bin_index * n_pairs * n_classes
        for z1 in range(n):
            _sum_stage_classes(stage_flat, z1 * n_classes, n * n_classes, entering_flat,
                               bin_offset + z1 * n * n_classes, labels, fids, error_of, capable, stay, move, efid,
                               estat, class_total, class_label)
        if bin_index + 1 < n_bins:
            top = -np.inf
            for p in range(n_pairs):
                u = pair_unordered[p]
                apply_bin(read, sample, u, bin_index, pair_swap[p], perm, entering[bin_index, p], cur_forward[p],
                          transfer_work, False)
                lg = emissions[sample, p, bin_index] + read_log[sample, u, bin_index]
                logs[p] = lg
                row_sum = 0.0
                for j in range(n_classes):
                    row_sum += cur_forward[p, j]
                if row_sum > 0.0 and lg > top:
                    top = lg
            scale = 0.0
            has_top = math.isfinite(top)
            for p in range(n_pairs):
                if has_top and logs[p] <= top:
                    weight_p = math.exp(logs[p] - top)
                    for j in range(n_classes):
                        cur_forward[p, j] *= weight_p
                        scale += cur_forward[p, j]
                else:
                    for j in range(n_classes):
                        cur_forward[p, j] = 0.0
            if scale > 0.0:
                for p in range(n_pairs):
                    for j in range(n_classes):
                        cur_forward[p, j] /= scale
    backward = np.ones((n_pairs, n_classes))
    new_backward = np.empty((n_pairs, n_classes))
    weight_c = np.empty((n_pairs, n_classes))
    weight_flat = weight_c.reshape(weight_c.size)
    mass_of = np.empty(n_pairs)
    # held-out work arrays
    named_mass = np.empty(named_count)
    order = np.empty(n_pairs, dtype=np.int64)
    rank_of = np.empty(n_pairs, dtype=np.int64)
    sort_scratch = np.empty(n_pairs, dtype=np.int64)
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
    decided = np.empty(longest, dtype=np.bool_)
    high_open = np.zeros((longest, n_pairs), dtype=np.bool_)
    row_seen = np.zeros(ALLELE_FACTOR_ROWS, dtype=np.bool_)
    ex_total = np.empty(longest)
    ex_named = np.empty((longest, named_count))
    exact_ratio = np.empty(longest)
    low_ratio = np.empty((longest, n_pairs))
    high_ratio = np.empty((longest, n_pairs))
    rem_unnamed_lo = np.empty((longest, n_pairs))
    rem_unnamed_hi = np.empty((longest, n_pairs))
    rem_open_total = np.empty((longest, n_pairs), dtype=np.int64)
    in_lo = np.empty((longest, named_count))
    in_hi = np.empty((longest, named_count))
    in_open = np.empty((longest, named_count), dtype=np.int64)
    total_named_open = np.empty(longest, dtype=np.int64)
    open_named_count = np.empty(longest, dtype=np.int64)
    open_named_xor = np.empty(longest, dtype=np.int64)
    sum_lo_tree = np.empty((longest, 2 * s_tree))
    sum_hi_tree = np.empty((longest, 2 * s_tree))
    max_lo_tree = np.empty((longest, 2 * s_tree))
    max_up_tree = np.empty((longest, 2 * s_tree))
    dfs_stack = np.empty(64, dtype=np.int64)
    eps_tree = 64.0 * 2.220446049250313e-16
    for bin_index in range(n_bins - 1, -1, -1):
        top = -np.inf
        top_mass = -np.inf
        for p in range(n_pairs):
            u = pair_unordered[p]
            apply_bin(read, sample, u, bin_index, pair_swap[p], perm, backward[p], weight_c[p], transfer_work, True)
            lg = emissions[sample, p, bin_index] + read_log[sample, u, bin_index]
            if bin_index == 0:
                lg += initial[p // n] + initial[p % n]
            logs[p] = lg
            w_sum = 0.0
            acc = 0.0
            for c in range(n_classes):
                wc = weight_c[p, c]
                w_sum += wc
                acc += entering[bin_index, p, c] * wc
            mass_of[p] = acc
            if w_sum > 0.0 and lg > top:
                top = lg
            if acc > 0.0 and lg > top_mass:
                top_mass = lg
        has_top = math.isfinite(top)
        has_top_mass = math.isfinite(top_mass)
        same_top = top_mass == top
        total = 0.0
        for p in range(n_pairs):
            if has_top and logs[p] <= top:
                e_value = math.exp(logs[p] - top)
                if bin_index > 0:
                    for c in range(n_classes):
                        weight_c[p, c] *= e_value
            else:
                e_value = 0.0
                if bin_index > 0:
                    for c in range(n_classes):
                        weight_c[p, c] = 0.0
            acc = mass_of[p]
            if acc > 0.0 and has_top_mass:
                mp = acc * e_value if same_top else acc * math.exp(logs[p] - top_mass)
            else:
                mp = 0.0
            mass_of[p] = mp
            total += mp
        if total > 0.0:
            for p in range(n_pairs):
                mass_of[p] /= total
        if want_masses or emission_masses:
            for p in range(n_pairs):
                mass = mass_of[p]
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
                named_mass[pair_named[p]] += mass_of[p]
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
                if m >= 1.0:
                    lower = 1.0
                elif m > 0.0:
                    d_lo = m + (1.0 - m) * math.exp(spread)
                    lower = m / d_lo if d_lo > 0.0 else 0.0
                else:
                    lower = 0.0
                if m < 1.0:
                    d_up = m + (1.0 - m) * math.exp(-spread)
                    upper = m / d_up if d_up > 0.0 else (1.0 if m > 0.0 else 0.0)
                else:
                    upper = 1.0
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
                    eg = math.exp(-g)
                    high_open[e, p] = False
                    if bypass[sample]:
                        if math.isfinite(eg):
                            low_ratio[e, p] = eg
                            high_ratio[e, p] = eg
                        else:
                            low_ratio[e, p] = 0.0
                            high_ratio[e, p] = 0.0
                            high_open[e, p] = True
                    else:
                        row = _factor_row(codes, alt, x, y, t, u)
                        fmin, fmax = np.inf, 0.0
                        for c in range(n_classes):
                            if not active_class[c]:
                                continue
                            f = factors[sample, t, row, c]
                            f = f ** w if w != 1.0 else f
                            fmin, fmax = min(fmin, f), max(fmax, f)
                        # a zero reachable class factor or overflow leaves the ratio unbounded above: counted apart
                        lo = eg / fmax if fmax > 0.0 else 0.0
                        low_ratio[e, p] = lo if math.isfinite(lo) else 0.0
                        if fmin > 0.0:
                            hi = eg / fmin
                            if math.isfinite(hi):
                                high_ratio[e, p] = hi
                            else:
                                high_ratio[e, p] = 0.0
                                high_open[e, p] = True
                        else:
                            high_ratio[e, p] = 0.0
                            high_open[e, p] = True
            _stable_argsort_desc(mass_of, order, sort_scratch)
            for r_i in range(n_pairs):
                rank_of[order[r_i]] = r_i
            for e in range(n_exact):
                decided[e] = False
                ex_total[e] = 0.0
                for qq in range(named_count):
                    ex_named[e, qq] = 0.0
                if not complete:
                    acc_u_lo = 0.0
                    acc_u_hi = 0.0
                    acc_open = np.int64(0)
                    for r_i in range(n_pairs - 1, -1, -1):
                        rem_unnamed_lo[e, r_i] = acc_u_lo
                        rem_unnamed_hi[e, r_i] = acc_u_hi
                        rem_open_total[e, r_i] = acc_open
                        p_r = order[r_i]
                        m_r = mass_of[p_r]
                        if m_r > 0.0:
                            if pair_named[p_r] < 0:
                                acc_u_lo += m_r * low_ratio[e, p_r]
                                acc_u_hi += m_r * high_ratio[e, p_r]
                            if high_open[e, p_r]:
                                acc_open += 1
                    tn_open = np.int64(0)
                    on_cnt = np.int64(0)
                    on_xor = np.int64(0)
                    for qq in range(named_count):
                        ilo = 0.0
                        ihi = 0.0
                        iop = np.int64(0)
                        for idx in range(named_offsets[qq], named_offsets[qq + 1]):
                            p_m = named_members[idx]
                            m_m = mass_of[p_m]
                            if m_m > 0.0:
                                ilo += m_m * low_ratio[e, p_m]
                                ihi += m_m * high_ratio[e, p_m]
                                if high_open[e, p_m]:
                                    iop += 1
                        in_lo[e, qq] = ilo
                        in_hi[e, qq] = ihi
                        in_open[e, qq] = iop
                        if iop > 0:
                            tn_open += iop
                            on_cnt += 1
                            on_xor ^= qq
                        sum_lo_tree[e, s_tree + qq] = ilo
                        sum_hi_tree[e, s_tree + qq] = ihi
                        max_lo_tree[e, s_tree + qq] = (1.0 - tau) * ilo + tau * ihi
                        max_up_tree[e, s_tree + qq] = np.inf if iop > 0 else (1.0 - tau) * ihi + tau * ilo
                    total_named_open[e] = tn_open
                    open_named_count[e] = on_cnt
                    open_named_xor[e] = on_xor
                    sum_lo_tree[e, s_tree + named_count] = acc_u_lo
                    sum_hi_tree[e, s_tree + named_count] = acc_u_hi
                    max_lo_tree[e, s_tree + named_count] = -np.inf
                    max_up_tree[e, s_tree + named_count] = -np.inf
                    for leaf in range(named_count + 1, s_tree):
                        sum_lo_tree[e, s_tree + leaf] = 0.0
                        sum_hi_tree[e, s_tree + leaf] = 0.0
                        max_lo_tree[e, s_tree + leaf] = -np.inf
                        max_up_tree[e, s_tree + leaf] = -np.inf
                    for node in range(s_tree - 1, 0, -1):
                        lc = node << 1
                        rc = lc + 1
                        sum_lo_tree[e, node] = sum_lo_tree[e, lc] + sum_lo_tree[e, rc]
                        sum_hi_tree[e, node] = sum_hi_tree[e, lc] + sum_hi_tree[e, rc]
                        lv = max_lo_tree[e, lc]
                        rv = max_lo_tree[e, rc]
                        max_lo_tree[e, node] = lv if lv >= rv else rv
                        lv = max_up_tree[e, lc]
                        rv = max_up_tree[e, rc]
                        max_up_tree[e, node] = lv if lv >= rv else rv
            start, stop = start_b, stop_b
            remaining = n_exact
            for rank in range(n_pairs):
                p = order[rank]
                if mass_of[p] <= 0.0:
                    for e in range(n_exact):
                        exact_ratio[e] = 0.0
                elif bypass[sample]:
                    for e in range(n_exact):
                        if not decided[e]:
                            exact_ratio[e] = np.inf if high_open[e, p] else low_ratio[e, p]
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
                        if decided[e]:
                            continue
                        t = exact_sites[e]
                        hidden, full = 0.0, 0.0
                        for c in range(n_classes):
                            hidden += along[t - start, c] * after[t - start, c]
                            full += along[t - start, c] * phi[t - start, c] * after[t - start, c]
                        repeated = x == y and x < alt.shape[0] - 1
                        g = w * _gl_term(alt, x, y, t, repeated, mixed, sample, t, log_floor)
                        if full > 0.0:
                            exact_ratio[e] = math.exp(-g) * hidden / full
                        elif hidden > 0.0:
                            exact_ratio[e] = np.inf
                        else:
                            exact_ratio[e] = 0.0
                # update the exact sums and segment-tree bounds with pair p, then decide every undecided site
                m = mass_of[p]
                q = pair_named[p]
                last = rank == n_pairs - 1
                for e in range(n_exact):
                    if decided[e]:
                        continue
                    if m > 0.0:
                        mr = m * exact_ratio[e]
                        ex_total[e] += mr
                        if q >= 0:
                            ex_named[e, q] += mr
                    if not complete and not last and m > 0.0:
                        if q >= 0:
                            old_op = in_open[e, q]
                            ilo = 0.0
                            ihi = 0.0
                            iop = np.int64(0)
                            for idx in range(named_offsets[q], named_offsets[q + 1]):
                                p_m = named_members[idx]
                                if rank_of[p_m] > rank:
                                    m_m = mass_of[p_m]
                                    if m_m > 0.0:
                                        ilo += m_m * low_ratio[e, p_m]
                                        ihi += m_m * high_ratio[e, p_m]
                                        if high_open[e, p_m]:
                                            iop += 1
                            in_lo[e, q] = ilo
                            in_hi[e, q] = ihi
                            in_open[e, q] = iop
                            if iop != old_op:
                                total_named_open[e] += iop - old_op
                                if old_op > 0 and iop == 0:
                                    open_named_count[e] -= 1
                                    open_named_xor[e] ^= q
                            _tree_update_sum(sum_lo_tree, e, s_tree, q, ilo)
                            _tree_update_sum(sum_hi_tree, e, s_tree, q, ihi)
                            aq = ex_named[e, q]
                            _tree_update_max(max_lo_tree, e, s_tree, q, aq + (1.0 - tau) * ilo + tau * ihi)
                            _tree_update_max(
                                max_up_tree, e, s_tree, q,
                                np.inf if iop > 0 else aq + (1.0 - tau) * ihi + tau * ilo,
                            )
                        else:
                            _tree_update_sum(sum_lo_tree, e, s_tree, named_count, rem_unnamed_lo[e, rank])
                            _tree_update_sum(sum_hi_tree, e, s_tree, named_count, rem_unnamed_hi[e, rank])
                if complete and not last:
                    continue
                for e in range(n_exact):
                    if decided[e]:
                        continue
                    t = exact_sites[e]
                    carrier = np.int64(-1)
                    carrier_low = 0.0
                    if last:
                        t_ex = ex_total[e]
                        finite_ex = t_ex > 0.0 and math.isfinite(t_ex)
                        best_up = 0.0
                        for qq in range(named_count):
                            lower = ex_named[e, qq] / t_ex if finite_ex else 0.0
                            if lower >= tau and (carrier < 0 or lower > carrier_low):
                                carrier, carrier_low = qq, lower
                            if lower > best_up:
                                best_up = lower
                        if carrier >= 0:
                            carrier_first[sample, t] = named_first[carrier]
                            carrier_second[sample, t] = named_second[carrier]
                            held_mass[sample, t] = carrier_low
                        else:
                            held_mass[sample, t] = best_up
                        route[sample, t] = 2
                        decided[e] = True
                        remaining -= 1
                        continue
                    t_ex = ex_total[e]
                    t_lo = sum_lo_tree[e, 1]
                    t_hi = sum_hi_tree[e, 1]
                    if not (math.isfinite(t_ex) and math.isfinite(t_lo) and math.isfinite(t_hi)
                            and math.isfinite(t_ex + t_lo) and math.isfinite(t_ex + t_hi)):
                        continue
                    t_open = rem_open_total[e, rank]
                    u_open = t_open - total_named_open[e]
                    on_cnt = open_named_count[e]
                    on_xor = open_named_xor[e]
                    thr_lo = tau * (t_ex + t_hi) * (1.0 - eps_tree)
                    # Phase A: find any named pair whose exact lower bound reaches tau
                    if t_open == 0:
                        if max_lo_tree[e, 1] >= thr_lo:
                            dfs_stack[0] = 1
                            sp = 1
                            while sp > 0:
                                sp -= 1
                                node = dfs_stack[sp]
                                if max_lo_tree[e, node] < thr_lo:
                                    continue
                                if node >= s_tree:
                                    qq = node - s_tree
                                    if qq < named_count:
                                        ilo = in_lo[e, qq]
                                        out_hi = _tree_sum_except(sum_hi_tree, e, s_tree, qq)
                                        denom_lo = t_ex + ilo + out_hi
                                        lower = ((ex_named[e, qq] + ilo) / denom_lo
                                                 if denom_lo > 0.0 and math.isfinite(denom_lo) else 0.0)
                                        if lower >= tau and (
                                            carrier < 0
                                            or lower > carrier_low
                                            or (lower == carrier_low and qq < carrier)
                                        ):
                                            carrier, carrier_low = qq, lower
                                else:
                                    lc = node << 1
                                    rc = lc + 1
                                    if max_lo_tree[e, rc] >= thr_lo:
                                        dfs_stack[sp] = rc
                                        sp += 1
                                    if max_lo_tree[e, lc] >= thr_lo:
                                        dfs_stack[sp] = lc
                                        sp += 1
                    elif u_open == 0 and on_cnt == 1:
                        qq = on_xor
                        ilo = in_lo[e, qq]
                        out_hi = _tree_sum_except(sum_hi_tree, e, s_tree, qq)
                        denom_lo = t_ex + ilo + out_hi
                        lower = ((ex_named[e, qq] + ilo) / denom_lo
                                 if denom_lo > 0.0 and math.isfinite(denom_lo) else 0.0)
                        if lower >= tau:
                            carrier, carrier_low = qq, lower
                    if carrier >= 0 and carrier_low > 0.5:
                        carrier_first[sample, t] = named_first[carrier]
                        carrier_second[sample, t] = named_second[carrier]
                        held_mass[sample, t] = carrier_low
                        route[sample, t] = 2
                        decided[e] = True
                        remaining -= 1
                        continue
                    # Phase B: check whether any named pair remains open (upper >= tau and lower < tau)
                    any_open = False
                    if (on_cnt >= 2 or (on_cnt == 1 and on_xor != carrier)) and tau <= 1.0:
                        any_open = True
                    else:
                        thr_up = tau * (t_ex + t_lo) * (1.0 - eps_tree)
                        if max_up_tree[e, 1] >= thr_up:
                            dfs_stack[0] = 1
                            sp = 1
                            while sp > 0:
                                sp -= 1
                                node = dfs_stack[sp]
                                if max_up_tree[e, node] < thr_up:
                                    continue
                                if node >= s_tree:
                                    qq = node - s_tree
                                    if qq < named_count and qq != carrier:
                                        if in_open[e, qq] > 0:
                                            upper = 1.0
                                        else:
                                            ihi = in_hi[e, qq]
                                            out_lo = _tree_sum_except(sum_lo_tree, e, s_tree, qq)
                                            denom_hi = t_ex + ihi + out_lo
                                            upper = ((ex_named[e, qq] + ihi) / denom_hi
                                                     if denom_hi > 0.0 and math.isfinite(denom_hi) else 1.0)
                                        if upper >= tau:
                                            if t_open - in_open[e, qq] > 0 or max_lo_tree[e, node] < thr_lo:
                                                lower = 0.0
                                            else:
                                                ilo = in_lo[e, qq]
                                                out_hi = _tree_sum_except(sum_hi_tree, e, s_tree, qq)
                                                denom_lo = t_ex + ilo + out_hi
                                                lower = ((ex_named[e, qq] + ilo) / denom_lo
                                                         if denom_lo > 0.0 and math.isfinite(denom_lo) else 0.0)
                                            if lower < tau:
                                                any_open = True
                                                break
                                else:
                                    lc = node << 1
                                    rc = lc + 1
                                    lv = max_up_tree[e, lc]
                                    rv = max_up_tree[e, rc]
                                    if lv >= rv:
                                        if rv >= thr_up:
                                            dfs_stack[sp] = rc
                                            sp += 1
                                        if lv >= thr_up:
                                            dfs_stack[sp] = lc
                                            sp += 1
                                    else:
                                        if lv >= thr_up:
                                            dfs_stack[sp] = lc
                                            sp += 1
                                        if rv >= thr_up:
                                            dfs_stack[sp] = rc
                                            sp += 1
                    if carrier >= 0 and not any_open:
                        carrier_first[sample, t] = named_first[carrier]
                        carrier_second[sample, t] = named_second[carrier]
                        held_mass[sample, t] = carrier_low
                        route[sample, t] = 2
                        decided[e] = True
                        remaining -= 1
                    elif not any_open and carrier < 0:
                        best_up = 0.0
                        for qq in range(named_count):
                            if in_open[e, qq] > 0:
                                upper = 1.0
                            else:
                                ihi = in_hi[e, qq]
                                out_lo = _tree_sum_except(sum_lo_tree, e, s_tree, qq)
                                denom_hi = t_ex + ihi + out_lo
                                upper = ((ex_named[e, qq] + ihi) / denom_hi
                                         if denom_hi > 0.0 and math.isfinite(denom_hi) else 1.0)
                            if upper > best_up:
                                best_up = upper
                        held_mass[sample, t] = best_up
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
        if scale > 0.0:
            for p in range(n_pairs):
                for c in range(n_classes):
                    backward[p, c] = new_backward[p, c] / scale
        else:
            for p in range(n_pairs):
                for c in range(n_classes):
                    backward[p, c] = 0.0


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
    named_count = np.int64(0)
    for a in range(n_labels):
        for b in range(a, n_labels):
            if named[a] and named[b]:
                named_count += 1
    named_first = np.empty(named_count, dtype=np.int64)
    named_second = np.empty(named_count, dtype=np.int64)
    label_pair_to_name = np.full((n_labels, n_labels), -1, dtype=np.int64)
    k = np.int64(0)
    for a in range(n_labels):
        for b in range(a, n_labels):
            if named[a] and named[b]:
                named_first[k] = a
                named_second[k] = b
                label_pair_to_name[a, b] = k
                label_pair_to_name[b, a] = k
                k += 1
    pair_named = np.full(n_pairs, -1, dtype=np.int64)
    named_counts = np.zeros(named_count, dtype=np.int64)
    for p in range(n_pairs):
        t1, t2 = p // n, p % n
        if fids[t1] == 0 and fids[t2] == 0:
            q = label_pair_to_name[labels[t1], labels[t2]]
            if q >= 0:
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
    s_tree = np.int64(1)
    while s_tree < named_count + 1:
        s_tree *= 2
    for sample in prange(n_samples):
        if eligible[sample]:
            _held_out_read_sample(
                np.int64(sample), emissions, read, read_log, pair_unordered, pair_swap, perm, read_init,
                labels, fids, error_of, capable, initial, want_masses, emission_masses, label_masses,
                starts, stops, first_label, second_label, codes, alt, tape_transition, factors, bypass,
                weight, mixed, candidate, tau, log_floor, complete,
                estat, efids, stays, moves, named_count, named_first, named_second, pair_named, named_offsets,
                named_members, s_tree, faithful_mass, carrier_first, carrier_second, route, held_mass,
            )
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
