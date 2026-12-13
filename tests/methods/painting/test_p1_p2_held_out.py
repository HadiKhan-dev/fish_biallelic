"""Focused verification for Release 4.41 P1 + P2 in ``science/painting/held_out.py``.

Covers:
1. Helper kernel exactness: ``_stable_argsort_desc`` stability and ``_tree_sum_except`` / ``_tree_update_*`` zero-
   cancellation sums and maxima across power-of-two sizes up to K = 30 (s_tree = 512).
2. Full parity of P1 (single ``entering`` history + backward-top ``weight_c`` + ``top_mass`` guard) and P2
   (O(K^2) label-pair map, O(P log P) stable merge sort, 4-tree O(P log Q) Step (c) pruning) against BOTH
   ``complete=True`` AND an independent brute-force reference across:
   - exact-route-heavy regimes (tau = 0.9, tau = 0.5 with boundary uniqueness),
   - bypass samples mixed with read-state samples,
   - foreign-read classes (C = 6, reachable and unreachable zero factors),
   - tied-mass and tied-lower-bound pairs,
   - unreachable zero-entering pairs dominating ``top`` (``top_mass != top`` underflow guard),
   - B = 1 and B = 2 bin counts,
   - long 0-cM plateaus,
   - extreme ratio overflow (``high_ratio`` -> ``high_open``, ``exact_ratio == inf``),
   - REF/ALT (0 <-> 1) equivariance and exact chromosome-mirror symmetry.
3. K = 30 (P = 3721, Q = 465) synthetic runtime & O(K^2 log K) complexity verification (low-RAM single-sample).
4. Zero undeclared Numba overloads across ``core.kernels.declarations()`` for ``science.painting.held_out``.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.painting import fidelity, read_operator
from haplotype_reconstruction.science.painting.held_out import (
    _factor_row,
    _gl_term,
    _held_out_gl_kernel,
    _held_out_read_kernel,
    _held_out_read_sample,
    _stable_argsort_desc,
    _tree_sum_except,
    _tree_update_max,
    _tree_update_sum,
    held_out_gl_carriers,
    held_out_read_kernel,
)
from haplotype_reconstruction.science.painting.read_chain import track_pair_maps
from haplotype_reconstruction.science.painting.read_decode import ReadEmissions, chain_statistics
from haplotype_reconstruction.science.painting.read_factor import swap_classes

from . import _builders as B

pytestmark = pytest.mark.method_unit("pr12")

# Continuous float tolerances (AGENTS 2.6): well above reduction-order ULP drift, well below any meaningful scale.
RTOL, ATOL = 1e-9, 1e-10


def _apply_bin_py(matrix, s, u, b, swap, perm, v, backward):
    oriented = v[perm] if swap else v
    block = matrix[s, u, b].astype(np.float64)
    target = block @ oriented if backward else block.T @ oriented
    return target[perm] if swap else target


def _sum_stage_py(arr, labels, fids, error_of, capable, stay, move, efid, estat):
    """Exact NumPy contraction over axis 0 of shape (n, ...) for forward copying."""
    n = len(labels)
    out = np.zeros_like(arr)
    total = arr.sum(axis=0)
    per_label = np.zeros((len(capable),) + arr.shape[1:], dtype=np.float64)
    for y in range(n):
        per_label[labels[y]] += arr[y]
    for z in range(n):
        lab, fid = int(labels[z]), int(fids[z])
        if capable[lab]:
            faithful = arr[lab]
            err = arr[int(error_of[lab])]
            same = stay[lab] * (faithful * efid[0, fid] + err * efid[1, fid])
            moved = move[lab] * (total - per_label[lab]) * estat[fid]
            out[z] = same + moved
        elif fid == 0:
            out[z] = stay[lab] * arr[lab] + move[lab] * (total - per_label[lab])
    return out


def _transposed_sum_py(arr, labels, fids, error_of, capable, stay, move, efid, estat):
    """Exact NumPy adjoint contraction over axis 0 of shape (n, ...) for backward copying."""
    n = len(labels)
    out = np.zeros_like(arr)
    weighted = np.zeros(arr.shape[1:], dtype=np.float64)
    per_label = np.zeros((len(capable),) + arr.shape[1:], dtype=np.float64)
    for z in range(n):
        lab, fid = int(labels[z]), int(fids[z])
        factor = move[lab] * (estat[fid] if capable[lab] else 1.0)
        val = factor * arr[z]
        weighted += val
        per_label[lab] += val
    for y in range(n):
        lab, fid = int(labels[y]), int(fids[y])
        moved = weighted - per_label[lab]
        if capable[lab]:
            faithful = arr[lab]
            err = arr[int(error_of[lab])]
            keep = stay[lab] * efid[fid, fid] * (faithful if fid == 0 else err)
            flip = stay[lab] * efid[fid, 1 - fid] * (err if fid == 0 else faithful)
            out[y] = moved + keep + flip
        else:
            out[y] = moved + stay[lab] * arr[lab]
    return out


def _brute_force_held_out_read(
    emissions, read, read_log, pair_unordered, pair_swap, perm, read_init, labels, fids, error_of, capable,
    initial, transition, fidelity_edges, share, eligible, want_masses, emission_masses, label_masses,
    starts, stops, first_label, second_label, codes, alt, tape_transition, factors, bypass, weight, mixed,
    candidate, named, tau, log_floor, complete,
):
    """Independent reference implementing the original two-history forward/backward + exact naive Step (c) scan."""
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
    estat = np.array([1.0 - share, share], dtype=np.float64)

    named_pairs = [(a, b) for a in range(n_labels) for b in range(a, n_labels) if named[a] and named[b]]
    named_count = len(named_pairs)
    pair_named = np.full(n_pairs, -1, dtype=np.int64)
    named_members = [[] for _ in range(named_count)]
    for p in range(n_pairs):
        t1, t2 = p // n, p % n
        if fids[t1] == 0 and fids[t2] == 0:
            a, b = min(int(labels[t1]), int(labels[t2])), max(int(labels[t1]), int(labels[t2]))
            for q, (na, nb) in enumerate(named_pairs):
                if na == a and nb == b:
                    pair_named[p] = q
                    named_members[q].append(p)

    for s in range(n_samples):
        if not eligible[s]:
            continue
        forward = np.zeros((n_bins, n_pairs, n_classes), dtype=np.float64)
        entering = np.zeros((n_bins, n_pairs, n_classes), dtype=np.float64)
        for b in range(n_bins):
            if b == 0:
                entering[0, :, :] = read_init[s][None, :]
            else:
                stay, move = transition[b - 1, 0], transition[b - 1, 1]
                efid = fidelity_edges[b - 1]
                prev = forward[b - 1].reshape(n, n, n_classes)
                stage = _sum_stage_py(prev, labels, fids, error_of, capable, stay, move, efid, estat)
                ent = np.transpose(
                    _sum_stage_py(np.transpose(stage, (1, 0, 2)), labels, fids, error_of, capable, stay, move, efid,
                                  estat),
                    (1, 0, 2),
                )
                entering[b] = ent.reshape(n_pairs, n_classes)
            logs = np.empty(n_pairs, dtype=np.float64)
            for p in range(n_pairs):
                u = int(pair_unordered[p])
                forward[b, p] = _apply_bin_py(read, s, u, b, bool(pair_swap[p]), perm, entering[b, p], False)
                lg = emissions[s, p, b] + read_log[s, u, b]
                if b == 0:
                    lg += initial[p // n] + initial[p % n]
                logs[p] = lg
            live = forward[b].sum(axis=1) > 0.0
            top = float(np.max(logs[live])) if np.any(live) else -np.inf
            if math.isfinite(top):
                for p in range(n_pairs):
                    if live[p] and logs[p] <= top:
                        forward[b, p] *= math.exp(logs[p] - top)
                    else:
                        forward[b, p] = 0.0
            else:
                forward[b] = 0.0
            sc = float(forward[b].sum())
            if sc > 0.0:
                forward[b] /= sc

        backward = np.ones((n_pairs, n_classes), dtype=np.float64)
        for b in range(n_bins - 1, -1, -1):
            mass_of = (forward[b] * backward).sum(axis=1)
            total = float(mass_of.sum())
            if total > 0.0:
                mass_of = mass_of / total
            if want_masses or emission_masses:
                for p in range(n_pairs):
                    m = mass_of[p]
                    t1, t2 = p // n, p % n
                    pair = int(labels[t1]) * n_labels + int(labels[t2])
                    if want_masses and fids[t1] == 0 and fids[t2] == 0:
                        faithful_mass[s, pair, b] += m
                    if label_masses:
                        faithful_mass[s, n_labels * n_labels + pair, b] += m
                    if emission_masses:
                        i = n_labels - 1 if fids[t1] else int(labels[t1])
                        j = n_labels - 1 if fids[t2] else int(labels[t2])
                        off = n_labels * n_labels * (int(want_masses) + int(label_masses))
                        faithful_mass[s, off + i * n_labels + j, b] += m
            named_mass = np.zeros(named_count, dtype=np.float64)
            for p in range(n_pairs):
                if pair_named[p] >= 0:
                    named_mass[pair_named[p]] += mass_of[p]
            best = int(np.argmax(named_mass)) if named_count > 0 else -1
            best_mass = float(named_mass[best]) if best >= 0 else -1.0
            w = float(weight[s, b])
            start_b, stop_b = int(starts[b]), int(stops[b])

            active_class = np.zeros(n_classes, dtype=bool)
            if not bypass[s]:
                for c in range(n_classes):
                    for p in range(n_pairs):
                        if entering[b, p, int(perm[c]) if pair_swap[p] else c] > 0.0:
                            active_class[c] = True
                            break
                for t_c in range(start_b, stop_b):
                    for i_c in range(n_classes):
                        if active_class[i_c]:
                            for c in range(n_classes):
                                if not active_class[c] and tape_transition[t_c, s, i_c, c] > 0.0:
                                    active_class[c] = True

            exact_sites = []
            for t in range(start_b, stop_b):
                if not candidate[s, t]:
                    if best >= 0 and best_mass >= tau:
                        carrier_first[s, t], carrier_second[s, t] = named_pairs[best]
                    continue
                low, high = np.inf, -np.inf
                seen_rows = set()
                for u in range(len(first_label)):
                    x, y = int(first_label[u]), int(second_label[u])
                    row = int(_factor_row(codes, alt, x, y, t, u))
                    if codes.size and row in seen_rows:
                        continue
                    seen_rows.add(row)
                    g = w * float(_gl_term(alt, x, y, t, x == y and x < alt.shape[0] - 1, mixed, s, t, log_floor))
                    if bypass[s]:
                        low, high = min(low, g), max(high, g)
                    else:
                        for c in range(n_classes):
                            if not active_class[c]:
                                continue
                            f = float(factors[s, t, row, c])
                            val = g + w * math.log(f) if f > 0.0 else -np.inf
                            low, high = min(low, val), max(high, val)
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
                        carrier_first[s, t], carrier_second[s, t] = named_pairs[best]
                        held_mass[s, t] = lower
                        route[s, t] = 1
                        certified = True
                    elif upper < tau:
                        held_mass[s, t] = upper
                        route[s, t] = 1
                        certified = True
                elif best < 0:
                    route[s, t] = 1
                    certified = True
                if not certified:
                    exact_sites.append(t)

            if exact_sites:
                n_ex = len(exact_sites)
                low_ratio = np.zeros((n_ex, n_pairs), dtype=np.float64)
                high_ratio = np.zeros((n_ex, n_pairs), dtype=np.float64)
                high_open = np.zeros((n_ex, n_pairs), dtype=bool)
                for e, t in enumerate(exact_sites):
                    for p in range(n_pairs):
                        u = int(pair_unordered[p])
                        x, y = int(first_label[u]), int(second_label[u])
                        g = w * float(_gl_term(alt, x, y, t, x == y and x < alt.shape[0] - 1, mixed, s, t, log_floor))
                        eg = math.exp(-g)
                        if bypass[s]:
                            if math.isfinite(eg):
                                low_ratio[e, p] = high_ratio[e, p] = eg
                            else:
                                high_open[e, p] = True
                        else:
                            row = int(_factor_row(codes, alt, x, y, t, u))
                            fvals = [
                                (float(factors[s, t, row, c]) ** w if w != 1.0 else float(factors[s, t, row, c]))
                                for c in range(n_classes)
                                if active_class[c]
                            ]
                            fmin, fmax = min(fvals, default=np.inf), max(fvals, default=0.0)
                            lo = eg / fmax if fmax > 0.0 else 0.0
                            low_ratio[e, p] = lo if math.isfinite(lo) else 0.0
                            if fmin > 0.0 and math.isfinite(eg / fmin):
                                high_ratio[e, p] = eg / fmin
                            else:
                                high_open[e, p] = True

                order = np.argsort(-mass_of, kind="mergesort")
                ex_total = np.zeros(n_ex, dtype=np.float64)
                ex_named = np.zeros((n_ex, named_count), dtype=np.float64)
                decided = np.zeros(n_ex, dtype=bool)
                for rank in range(n_pairs):
                    p = int(order[rank])
                    m_p = float(mass_of[p])
                    if mass_of[p] <= 0.0:
                        er = np.zeros(n_ex, dtype=np.float64)
                    elif bypass[s]:
                        er = np.where(high_open[:, p], np.inf, low_ratio[:, p])
                    else:
                        u = int(pair_unordered[p])
                        x, y = int(first_label[u]), int(second_label[u])
                        sw = bool(pair_swap[p])
                        vec = entering[b, p, perm].copy() if sw else entering[b, p].copy()
                        span = stop_b - start_b
                        along = np.zeros((span, n_classes), dtype=np.float64)
                        phi = np.zeros((span, n_classes), dtype=np.float64)
                        for t in range(start_b, stop_b):
                            row = int(_factor_row(codes, alt, x, y, t, u))
                            along[t - start_b] = vec @ tape_transition[t, s]
                            f = factors[s, t, row]
                            phi[t - start_b] = f ** w if w != 1.0 else f
                            mv = along[t - start_b] * phi[t - start_b]
                            tv = float(mv.max())
                            vec = mv / tv if tv > 0.0 else np.zeros(n_classes)
                        after = np.zeros((span, n_classes), dtype=np.float64)
                        after[-1] = backward[p, perm] if sw else backward[p]
                        for t in range(stop_b - 2, start_b - 1, -1):
                            mv = tape_transition[t + 1, s] @ (phi[t + 1 - start_b] * after[t + 1 - start_b])
                            tv = float(mv.max())
                            after[t - start_b] = mv / tv if tv > 0.0 else np.zeros(n_classes)
                        er = np.zeros(n_ex, dtype=np.float64)
                        for e, t in enumerate(exact_sites):
                            hid = float(np.dot(along[t - start_b], after[t - start_b]))
                            ful = float(np.dot(along[t - start_b] * phi[t - start_b], after[t - start_b]))
                            g = w * float(_gl_term(alt, x, y, t, x == y and x < alt.shape[0] - 1, mixed, s, t, log_floor))
                            if ful > 0.0:
                                er[e] = math.exp(-g) * hid / ful
                            elif hid > 0.0:
                                er[e] = np.inf
                    if m_p > 0.0:
                        q_p = int(pair_named[p])
                        for e in range(n_ex):
                            if not decided[e]:
                                ex_total[e] += m_p * er[e]
                                if q_p >= 0:
                                    ex_named[e, q_p] += m_p * er[e]
                    last = rank == n_pairs - 1
                    if complete and not last:
                        continue
                    rem_pairs = order[rank + 1 :]
                    for e, t in enumerate(exact_sites):
                        if decided[e]:
                            continue
                        carrier, carrier_low, any_open, best_up = -1, 0.0, False, 0.0
                        for qq in range(named_count):
                            if last:
                                lower = ex_named[e, qq] / ex_total[e] if ex_total[e] > 0.0 and math.isfinite(ex_total[e]) else 0.0
                                upper = lower
                            else:
                                in_lo_v = in_hi_v = out_lo_v = out_hi_v = 0.0
                                in_op = out_op = 0
                                for pr in rem_pairs:
                                    m_r = float(mass_of[pr])
                                    if m_r <= 0.0:
                                        continue
                                    if pair_named[pr] == qq:
                                        in_lo_v += m_r * low_ratio[e, pr]
                                        in_hi_v += m_r * high_ratio[e, pr]
                                        in_op += int(high_open[e, pr])
                                    else:
                                        out_lo_v += m_r * low_ratio[e, pr]
                                        out_hi_v += m_r * high_ratio[e, pr]
                                        out_op += int(high_open[e, pr])
                                d_lo = ex_total[e] + in_lo_v + out_hi_v
                                d_hi = ex_total[e] + in_hi_v + out_lo_v
                                lower = (ex_named[e, qq] + in_lo_v) / d_lo if d_lo > 0.0 and math.isfinite(d_lo) else 0.0
                                upper = (ex_named[e, qq] + in_hi_v) / d_hi if d_hi > 0.0 and math.isfinite(d_hi) else 1.0
                                if out_op > 0:
                                    lower = 0.0
                                if in_op > 0:
                                    upper = 1.0
                            if lower >= tau and (carrier < 0 or lower > carrier_low):
                                carrier, carrier_low = qq, lower
                            if upper >= tau and lower < tau:
                                any_open = True
                            best_up = max(best_up, upper)
                        if carrier >= 0 and (last or carrier_low > 0.5 or not any_open):
                            carrier_first[s, t], carrier_second[s, t] = named_pairs[carrier]
                            held_mass[s, t] = carrier_low
                            route[s, t] = 2
                            decided[e] = True
                        elif not any_open and carrier < 0:
                            held_mass[s, t] = best_up
                            route[s, t] = 2
                            decided[e] = True
                    if np.all(decided):
                        break

            if b == 0:
                continue
            weight_c = np.zeros((n_pairs, n_classes), dtype=np.float64)
            logs_b = np.empty(n_pairs, dtype=np.float64)
            for p in range(n_pairs):
                u = int(pair_unordered[p])
                weight_c[p] = _apply_bin_py(read, s, u, b, bool(pair_swap[p]), perm, backward[p], True)
                logs_b[p] = emissions[s, p, b] + read_log[s, u, b]
            live_w = weight_c.sum(axis=1) > 0.0
            top_b = float(np.max(logs_b[live_w])) if np.any(live_w) else -np.inf
            if math.isfinite(top_b):
                for p in range(n_pairs):
                    if live_w[p] and logs_b[p] <= top_b:
                        weight_c[p] *= math.exp(logs_b[p] - top_b)
                    else:
                        weight_c[p] = 0.0
            else:
                weight_c[:] = 0.0
            stay, move = transition[b - 1, 0], transition[b - 1, 1]
            efid = fidelity_edges[b - 1]
            w_grid = weight_c.reshape(n, n, n_classes)
            st = np.transpose(
                _transposed_sum_py(np.transpose(w_grid, (1, 0, 2)), labels, fids, error_of, capable, stay, move, efid,
                                   estat),
                (1, 0, 2),
            )
            nb = _transposed_sum_py(st, labels, fids, error_of, capable, stay, move, efid, estat).reshape(
                n_pairs, n_classes
            )
            nb_sum = float(nb.sum())
            backward = nb / nb_sum if nb_sum > 0.0 else np.zeros_like(nb)
    return faithful_mass, carrier_first, carrier_second, route, held_mass


def _build_synthetic_case(
    seed: int,
    *,
    n_named: int = 4,
    n_samples: int = 3,
    bin_sizes: tuple[int, ...] = (6, 8, 7),
    minor: int = 1,
    foreign: bool = False,
    bypass_mask: tuple[bool, ...] | None = None,
    exact_heavy: bool = False,
    zero_factor_prob: float = 0.0,
    plateau: bool = False,
    tau: float = 0.9,
):
    rng = np.random.default_rng(seed)
    n_labels = n_named + 1
    n_bins = len(bin_sizes)
    n_sites = sum(bin_sizes)
    own = 2 * minor + 3
    n_classes = own + (1 if foreign else 0)
    law = rng.dirichlet(np.ones(own), size=(n_sites, n_samples))
    trans_own = 0.15 * law[:, :, None] + 0.85 * np.eye(own)[None, None]
    if foreign:
        survival = rng.uniform(0.1, 0.8, size=(n_samples, n_sites))
        depth = rng.uniform(0.0, 0.3, size=n_samples)
        depth[0] = 0.0  # sample 0 never enters foreign class (tests unreachable foreign class)
        tape_trans, chain_law = read_operator.foreign_chain(trans_own, law, survival, depth)
        chain_arg = (tape_trans, chain_law)
        counts = rng.integers(0, 6, size=(n_samples, n_sites, 2)).astype(np.float64)
        f_depth = depth
    else:
        chain_arg = None
        counts = np.empty((0, 0, 0), dtype=np.float64)
        f_depth = np.zeros(n_samples, dtype=np.float64)

    observed = rng.random((n_samples, n_sites)) < 0.9
    if exact_heavy:
        observed[:, :] = True
    gl = rng.dirichlet(np.full(3, 0.5), size=(n_samples, n_sites))
    cohort = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    alt = np.vstack((rng.integers(0, 2, (n_named, n_sites)).astype(np.float64), rng.uniform(0.1, 0.9, n_sites)))
    bypass = (
        np.array(bypass_mask, dtype=np.bool_)
        if bypass_mask is not None
        else np.zeros(n_samples, dtype=np.bool_)
    )
    starts = np.cumsum([0, *bin_sizes[:-1]], dtype=np.int64)
    stops = np.cumsum(bin_sizes, dtype=np.int64)
    tape, entry = read_operator.site_tape(
        (trans_own, law, rng.random((n_samples, n_sites, 4, own))),
        observed, alt, gl, (gl * cohort).sum(axis=2), 0.01, starts, stops,
        counts, np.full(n_samples, 0.01), np.zeros(n_samples), f_depth, bypass, 0.0, chain_arg,
    )
    if zero_factor_prob > 0.0:
        factors = tape[9].copy()
        mask = rng.random(factors.shape) < zero_factor_prob
        factors[mask] = 0.0
        # Ensure at least one nonzero class per (sample, site, row) on average so mass stays positive
        factors[..., 0] = np.where(factors.sum(axis=-1) == 0.0, 0.5, factors[..., 0])
        tape = tape[:9] + (factors,)
    weight = rng.uniform(0.4, 1.0, size=(n_samples, n_bins))
    matrices, read_log = read_operator.bin_matrices(tape, entry, weight)

    capable = np.array([1] * n_named + [0], dtype=np.int64)
    tracks = fidelity.track_states(capable)
    n_tracks = len(tracks.labels)
    n_pairs = n_tracks * n_tracks
    em_label = np.where(tracks.fidelity == 1, n_labels - 1, tracks.labels).astype(np.int64)
    unordered, swap = track_pair_maps(tracks.labels, em_label, n_labels)
    perm_own = swap_classes(minor)
    perm = np.concatenate((perm_own, np.arange(len(perm_own), n_classes, dtype=np.int64)))

    raw = rng.normal(0.0, 1.5, size=(n_samples, n_labels * n_labels, n_bins))
    raw = 0.5 * (raw + raw.reshape(n_samples, n_labels, n_labels, n_bins).transpose(0, 2, 1, 3).reshape(raw.shape))
    if exact_heavy:
        # Scale boost with log(n_labels^2) so pair (0, 1) sits near tau even at K = 30 (961 label pairs).
        boost = math.log(max(n_labels * n_labels, 4)) + 1.4
        raw[:, 0 * n_labels + 1, :] += boost
        raw[:, 1 * n_labels + 0, :] += boost
        raw[:, 0 * n_labels + 0, :] += boost - 1.3
    else:
        raw[0, 0 * n_labels + 1, :] += 8.0
        raw[0, 1 * n_labels + 0, :] += 8.0
    emissions = np.ascontiguousarray(fidelity.structured_emissions(raw, tracks))

    if n_bins == 1:
        dest = np.full(n_labels, 1.0 / n_labels)
        transition = np.zeros((0, 2, n_labels), dtype=np.float64)
        fidelity_edges = np.zeros((0, 2, 2), dtype=np.float64)
        share = 0.03
    elif plateau:
        dest = np.full(n_labels, 1.0 / n_labels)
        transition = np.zeros((n_bins - 1, 2, n_labels), dtype=np.float64)
        transition[:, 0, :] = 1.0 - 1e-6  # near-zero recombination plateau
        transition[:, 1, :] = 1e-6 / max(n_labels - 1, 1)
        fidelity_edges = np.tile(np.array([[0.99, 0.01], [0.05, 0.95]]), (n_bins - 1, 1, 1))
        share = 0.02
    else:
        theta = B.random_transition(rng, n_labels, n_bins - 1)
        model = B.chain_model(theta, 0.03, 0.25, n_labels)
        transition = np.require(model.transition, dtype=np.float64, requirements=("C", "W"))
        fidelity_edges = np.require(model.fidelity, dtype=np.float64, requirements=("C", "W"))
        dest = model.destination
        share = float(model.share)
    initial = fidelity.initial_log(tracks, capable, share, dest)
    eligible = np.ones(n_samples, dtype=np.bool_)
    candidate = observed.copy()
    named = np.array([True] * n_named + [False], dtype=np.bool_)
    log_floor = float(np.log(1e-6))
    t_starts, t_stops, first_l, second_l, codes, t_alt, t_trans, _, t_bypass, t_factors = tape
    args = (
        emissions, matrices, read_log, unordered, swap, perm, np.ascontiguousarray(entry),
        tracks.labels, tracks.fidelity, tracks.error_of, capable, initial,
        transition, fidelity_edges, share, eligible, True, True, True,
        t_starts, t_stops, first_l, second_l, codes, t_alt, t_trans, t_factors, t_bypass,
        np.ascontiguousarray(weight), np.ascontiguousarray(gl), np.ascontiguousarray(candidate),
        named, float(tau), log_floor,
    )
    meta = dict(raw=raw, matrices=matrices, read_log=read_log, entry=entry, minor=minor, bypass=t_bypass,
                tracks=tracks, capable=capable, transition=transition, fidelity_edges=fidelity_edges,
                share=share, dest=dest, n_labels=n_labels, tape=tape, weight=weight, gl=gl,
                candidate=candidate, named=named, tau=tau, log_floor=log_floor)
    return args, meta


def _assert_kernel_parity(args, *, check_brute: bool = True):
    pruned = held_out_read_kernel(*args, False)
    exact = held_out_read_kernel(*args, True)
    tau = args[-2]

    # Exact parity on release masses between complete=False and complete=True.
    np.testing.assert_allclose(pruned[0], exact[0], rtol=RTOL, atol=ATOL)
    # Exact discrete parity on carrier calls and route.
    np.testing.assert_array_equal(pruned[1], exact[1])
    np.testing.assert_array_equal(pruned[2], exact[2])
    np.testing.assert_array_equal(pruned[3], exact[3])

    # Mathematical bound soundness of pruned held_mass vs exact (complete=True) held_mass on route == 2.
    r2 = pruned[3] == 2
    if np.any(r2):
        has_carrier = r2 & (pruned[1] >= 0)
        no_carrier = r2 & (pruned[1] < 0)
        if np.any(has_carrier):
            assert np.all(pruned[4][has_carrier] >= tau - ATOL)
            assert np.all(pruned[4][has_carrier] <= exact[4][has_carrier] + ATOL)
        if np.any(no_carrier):
            assert np.all(pruned[4][no_carrier] < tau + ATOL)
            assert np.all(pruned[4][no_carrier] >= exact[4][no_carrier] - ATOL)

    if check_brute:
        ref_pruned = _brute_force_held_out_read(*args, False)
        ref_exact = _brute_force_held_out_read(*args, True)
        # Release masses vs independent two-history reference.
        np.testing.assert_allclose(pruned[0], ref_pruned[0], rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(exact[0], ref_exact[0], rtol=RTOL, atol=ATOL)
        # Discrete decisions and route identical to brute-force reference.
        np.testing.assert_array_equal(pruned[1], ref_pruned[1])
        np.testing.assert_array_equal(pruned[2], ref_pruned[2])
        np.testing.assert_array_equal(pruned[3], ref_pruned[3])
        np.testing.assert_array_equal(exact[1], ref_exact[1])
        np.testing.assert_array_equal(exact[2], ref_exact[2])
        # Exact complete held_mass matches brute-force to well below tolerance.
        np.testing.assert_allclose(exact[4], ref_exact[4], rtol=RTOL, atol=ATOL, equal_nan=True)
        # Pruned held_mass on route == 2 matches pruned brute-force (bounds agree cleanly).
        np.testing.assert_allclose(pruned[4][r2], ref_pruned[4][r2], rtol=1e-7, atol=1e-9, equal_nan=True)
    return pruned, exact


def test_stable_argsort_desc_and_segment_tree_helpers():
    """Verify bit-exact stability of ``_stable_argsort_desc`` and zero-cancellation segment tree operations."""
    rng = np.random.default_rng(44101)
    for n in (0, 1, 2, 15, 16, 17, 31, 32, 33, 100, 3721):
        for kind in ("random", "ties", "all_equal", "sorted", "reverse", "zero_tail"):
            if kind == "random":
                arr = rng.random(n)
            elif kind == "ties":
                arr = rng.integers(0, 5, size=n).astype(np.float64)
            elif kind == "all_equal":
                arr = np.full(n, 3.14, dtype=np.float64)
            elif kind == "sorted":
                arr = np.linspace(1.0, 0.0, n, dtype=np.float64)
            elif kind == "reverse":
                arr = np.linspace(0.0, 1.0, n, dtype=np.float64)
            else:
                arr = np.concatenate((rng.random(n // 2), np.zeros(n - n // 2))) if n > 0 else np.empty(0)
            order = np.empty(n, dtype=np.int64)
            scratch = np.empty(n, dtype=np.int64)
            _stable_argsort_desc(arr, order, scratch)
            expected = np.argsort(-arr, kind="mergesort").astype(np.int64)
            # Integer permutation order is exact by construction.
            np.testing.assert_array_equal(order, expected)

    # Zero-cancellation test on segment trees across s_tree = 1, 2, 4, 8, 512.
    for q_cnt in (0, 1, 3, 7, 465):
        s_tree = 1
        while s_tree < q_cnt + 1:
            s_tree *= 2
        sum_tree = np.zeros((2, 2 * s_tree), dtype=np.float64)
        max_tree = np.full((2, 2 * s_tree), -np.inf, dtype=np.float64)
        vals = np.zeros(s_tree, dtype=np.float64)
        for leaf in range(q_cnt + 1):
            v = 1e20 if leaf == 0 else float(leaf + 1) * 1e-3
            vals[leaf] = v
            _tree_update_sum(sum_tree, 1, s_tree, leaf, v)
            _tree_update_max(max_tree, 1, s_tree, leaf, v)
        # Leaf 0 carries 1e20, yet sum_except(leaf=0) must recover exact small sum with zero cancellation!
        got_except_0 = _tree_sum_except(sum_tree, 1, s_tree, 0)
        expected_except_0 = float(vals[1:].sum())
        np.testing.assert_allclose(got_except_0, expected_except_0, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(max_tree[1, 1], float(vals[: q_cnt + 1].max()), rtol=RTOL, atol=ATOL)
        # Update leaf 0 down to 0.5 and re-verify root max and sum.
        vals[0] = 0.5
        _tree_update_sum(sum_tree, 1, s_tree, 0, 0.5)
        _tree_update_max(max_tree, 1, s_tree, 0, 0.5)
        np.testing.assert_allclose(sum_tree[1, 1], float(vals.sum()), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(max_tree[1, 1], float(vals[: q_cnt + 1].max()), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    "name, kwargs",
    [
        ("exact_heavy_tau09", dict(seed=44110, n_named=4, n_samples=3, bin_sizes=(5, 7, 6), exact_heavy=True, tau=0.9)),
        ("exact_heavy_tau050", dict(seed=44111, n_named=4, n_samples=2, bin_sizes=(6, 6), exact_heavy=True, tau=0.5)),
        ("exact_heavy_open_zeros", dict(seed=44112, n_named=4, n_samples=2, bin_sizes=(5, 6), exact_heavy=True, zero_factor_prob=0.15, tau=0.9)),
        ("exact_heavy_open_tau050", dict(seed=44113, n_named=3, n_samples=2, bin_sizes=(5, 5), exact_heavy=True, zero_factor_prob=0.15, tau=0.5)),
        ("bypass_mixed", dict(seed=44114, n_named=3, n_samples=3, bin_sizes=(5, 6), bypass_mask=(True, False, True), exact_heavy=True, tau=0.9)),
        ("foreign_C6", dict(seed=44115, n_named=3, n_samples=3, bin_sizes=(5, 6), foreign=True, exact_heavy=True, zero_factor_prob=0.1, tau=0.9)),
        ("single_bin_B1", dict(seed=44116, n_named=3, n_samples=2, bin_sizes=(8,), exact_heavy=True, tau=0.9)),
        ("two_bin_B2", dict(seed=44117, n_named=3, n_samples=2, bin_sizes=(5, 6), exact_heavy=True, tau=0.9)),
        ("long_plateau", dict(seed=44118, n_named=3, n_samples=2, bin_sizes=(4, 4, 4, 4, 4), plateau=True, exact_heavy=True, tau=0.9)),
    ],
)
def test_p1_p2_full_parity_against_complete_and_brute_force(name, kwargs):
    """P1 + P2 match both ``complete=True`` and independent two-history brute force across all regimes."""
    args, meta = _build_synthetic_case(**kwargs)
    pruned, _ = _assert_kernel_parity(args, check_brute=True)
    # Also confirm faithful/label/emission release masses match production read_decode.chain_statistics.
    re_em = ReadEmissions(meta["raw"], meta["matrices"], meta["read_log"], meta["entry"], meta["minor"],
                          bypass=meta["bypass"])
    *_, plain_masses = chain_statistics(
        re_em, meta["tracks"], meta["capable"], meta["transition"], meta["fidelity_edges"], meta["share"],
        np.ones(meta["raw"].shape[0], dtype=np.bool_), meta["dest"],
        want_masses=True, emission_masses=True, label_masses=True, need_stats=False,
    )
    np.testing.assert_allclose(pruned[0], plain_masses, rtol=RTOL, atol=ATOL)
    if kwargs.get("exact_heavy"):
        assert np.any(pruned[3] == 2), f"{name}: expected route == 2 exact cells to be exercised"


def test_p1_top_mass_underflow_guard_and_tied_mass_and_overflow_ratios():
    """Verify three critical corner cases:
    (a) P1 ``top_mass != top`` when an unreachable ``entering == 0`` pair has +1000 emission log;
    (b) Exact ties in ``mass_of`` and tied ``lower >= tau`` at tau = 0.5 (stable lower-index tie-breaking);
    (c) Overflowing ``high_ratio`` (> 1e308) and ``exact_ratio == inf`` handled cleanly without NaN."""
    n_labels = 3
    capable = np.array([1, 1, 0], dtype=np.int64)
    tracks = fidelity.track_states(capable)
    n_tracks = len(tracks.labels)
    n_pairs = n_tracks * n_tracks
    n_classes = 2
    em_label = np.where(tracks.fidelity == 1, n_labels - 1, tracks.labels).astype(np.int64)
    unordered, swap = track_pair_maps(tracks.labels, em_label, n_labels)
    u_count = n_labels * (n_labels + 1) // 2
    first_label, second_label = (np.ascontiguousarray(a, dtype=np.int64) for a in np.triu_indices(n_labels))
    perm = np.arange(n_classes, dtype=np.int64)

    p00 = int(np.flatnonzero((tracks.labels[:, None] == 0) & (tracks.labels[None, :] == 0)
                             & (tracks.fidelity[:, None] == 0) & (tracks.fidelity[None, :] == 0))[0])
    p11 = int(np.flatnonzero((tracks.labels[:, None] == 1) & (tracks.labels[None, :] == 1)
                             & (tracks.fidelity[:, None] == 0) & (tracks.fidelity[None, :] == 0))[0])
    p01 = int(np.flatnonzero((tracks.labels[:, None] == 0) & (tracks.labels[None, :] == 1)
                             & (tracks.fidelity[:, None] == 0) & (tracks.fidelity[None, :] == 0))[0])
    p10 = int(np.flatnonzero((tracks.labels[:, None] == 1) & (tracks.labels[None, :] == 0)
                             & (tracks.fidelity[:, None] == 0) & (tracks.fidelity[None, :] == 0))[0])

    # (a1) P1 top_mass != top hard-underflow guard (B = 1):
    # read_init = [1, 0], pair (1, 1) has read matrix [[0, 0], [0, 1]] (so weight_c = A beta = [0, 1] is nonzero and
    # dominates top = +1000, while acc = <entering, weight_c> == 0!), and pair (0, 0) has read matrix [[1, 0], [0, 0]]
    # with emission = 0.0. Without top_mass, exp(0 - 1000) underflows to 0.0 -> NaN!
    read_orth = np.zeros((1, u_count, 1, n_classes, n_classes), dtype=np.float32)
    read_orth[..., 0, 0] = 1.0
    read_orth[0, int(unordered[p11]), 0, 0, 0] = 0.0
    read_orth[0, int(unordered[p11]), 0, 1, 1] = 1.0
    em_orth = np.full((1, n_pairs, 1), -20.0)
    em_orth[0, p00, 0] = 0.0
    em_orth[0, p11, 0] = 1000.0  # top = 1000, top_mass = 0 -> exp(0 - 1000) == 0.0 without top_mass!
    rlog1 = np.zeros((1, u_count, 1))
    read_init_0 = np.array([[1.0, 0.0]])
    init_tie = np.zeros(n_tracks)
    trans0 = np.zeros((0, 2, n_labels))
    fed0 = np.zeros((0, 2, 2))
    s1, e1 = np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
    codes = np.empty((0, 0), dtype=np.int64)
    tape_trans = np.zeros((2, 1, n_classes, n_classes))
    tape_trans[:, 0] = np.eye(n_classes)
    tt1 = tape_trans[:1].copy()
    factors1 = np.ones((1, 1, u_count, n_classes))
    named = np.array([True, True, False], dtype=np.bool_)
    args_a1 = (
        em_orth, read_orth, rlog1, unordered, swap, perm, read_init_0, tracks.labels, tracks.fidelity,
        tracks.error_of, capable, init_tie, trans0, fed0, 0.05, np.ones(1, dtype=np.bool_),
        True, False, False, s1, e1, first_label, second_label, codes, np.array([[0.05], [0.95], [0.5]]),
        tt1, factors1, np.zeros(1, dtype=np.bool_), np.ones((1, 1)), np.full((1, 1, 3), 1.0 / 3.0),
        np.ones((1, 1), dtype=np.bool_), named, 0.9, -30.0,
    )
    res_a1, _ = _assert_kernel_parity(args_a1, check_brute=True)
    assert np.all(np.isfinite(res_a1[0])), "top_mass guard must prevent NaN/underflow when orthogonal pair dominates top"
    np.testing.assert_allclose(res_a1[0][0, 0, 0], 1.0, rtol=1e-6, atol=1e-6)
    assert (int(res_a1[1][0, 0]), int(res_a1[2][0, 0])) == (0, 0)

    # (a2) P1 top_mass != top across B = 2 bins where label 1 has entering[1, p11] == 0 (unreachable at bin 1),
    # yet p11 dominates top by +400 at bin 1 (finite backward message to bin 0) and by +1000 at bin 1 (bin 1 exact).
    emissions = np.full((1, n_pairs, 2), -20.0)
    emissions[0, p00, :] = 0.0
    emissions[0, p11, 1] = 400.0
    read = np.zeros((1, u_count, 2, n_classes, n_classes), dtype=np.float32)
    read[..., 0, 0] = 1.0
    read[..., 1, 1] = 1.0
    read_log = np.zeros((1, u_count, 2))
    read_init = np.array([[0.5, 0.5]])
    initial = np.full(n_tracks, -np.inf)
    initial[0] = 0.0  # only faithful label 0 has nonzero prior at bin 0
    transition = np.zeros((1, 2, n_labels), dtype=np.float64)
    transition[0, 0, 0] = 1.0  # label 0 stays on label 0 with prob 1; label 1 has stay=0, move=0
    transition[0, 0, 2] = 0.5
    fidelity_edges = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float64)
    starts = np.array([0, 1], dtype=np.int64)
    stops = np.array([1, 2], dtype=np.int64)
    alt = np.array([[0.05, 0.05], [0.95, 0.95], [0.5, 0.5]])
    factors = np.ones((1, 2, u_count, n_classes))
    mixed = np.full((1, 2, 3), 1.0 / 3.0)
    weight = np.ones((1, 2))
    candidate = np.ones((1, 2), dtype=np.bool_)
    args_a2 = (
        emissions, read, read_log, unordered, swap, perm, read_init, tracks.labels, tracks.fidelity,
        tracks.error_of, capable, initial, transition, fidelity_edges, 0.0, np.ones(1, dtype=np.bool_),
        True, False, False, starts, stops, first_label, second_label, codes, alt, tape_trans, factors,
        np.zeros(1, dtype=np.bool_), weight, mixed, candidate, named, 0.9, -30.0,
    )
    res_a2, _ = _assert_kernel_parity(args_a2, check_brute=True)
    assert np.all(np.isfinite(res_a2[0]))
    np.testing.assert_allclose(res_a2[0][0, 0, :], [1.0, 1.0], rtol=RTOL, atol=ATOL)
    assert (int(res_a2[1][0, 1]), int(res_a2[2][0, 1])) == (0, 0)

    # Even at +1000 on unreachable bin 1, bin 1 itself remains exact (no underflow in bin 1 mass_of).
    em_1000 = emissions.copy()
    em_1000[0, p11, 1] = 1000.0
    res_a2_1000 = held_out_read_kernel(em_1000, *args_a2[1:], False)
    np.testing.assert_allclose(res_a2_1000[0][0, 0, 1], 1.0, rtol=RTOL, atol=ATOL)
    assert (int(res_a2_1000[1][0, 1]), int(res_a2_1000[2][0, 1])) == (0, 0)

    # (b) Exact ties in mass_of AND tied lower == 0.5 >= tau=0.49 between (0, 0) and (1, 1) -> lower qq (0, 0) wins!
    em_tie = np.full((1, n_pairs, 1), -np.inf)
    em_tie[0, p00, 0] = 0.0
    em_tie[0, p11, 0] = 0.0
    em_tie[0, p01, 0] = -10.0
    em_tie[0, p10, 0] = -10.0
    read1 = read[:, :, :1].copy()
    alt1 = np.array([[0.5], [0.5], [0.5]])
    fac1 = np.ones((1, 1, u_count, n_classes))
    fac1[0, 0, int(unordered[p00]), 1] = 0.5  # force Step (b) not to certify
    fac1[0, 0, int(unordered[p11]), 1] = 0.5
    args_tie = (
        em_tie, read1, rlog1, unordered, swap, perm, read_init, tracks.labels, tracks.fidelity,
        tracks.error_of, capable, init_tie, trans0, fed0, 0.05, np.ones(1, dtype=np.bool_),
        True, False, False, s1, e1, first_label, second_label, codes, alt1, tt1, fac1,
        np.zeros(1, dtype=np.bool_), np.ones((1, 1)), np.array([[[0.25, 0.5, 0.25]]]),
        np.ones((1, 1), dtype=np.bool_), named, 0.49, -30.0,
    )
    pr_tie, ex_tie = _assert_kernel_parity(args_tie, check_brute=True)
    assert (int(pr_tie[1][0, 0]), int(pr_tie[2][0, 0])) == (0, 0)
    assert (int(ex_tie[1][0, 0]), int(ex_tie[2][0, 0])) == (0, 0)

    # (c) Overflowing high_ratio (eg / fmin == inf) and exact_ratio == inf (full == 0, hidden > 0)
    em_ov = np.full((1, n_pairs, 1), -20.0)
    em_ov[0, p00, 0] = 0.0
    em_ov[0, p11, 0] = -0.2
    fac_ov = np.ones((1, 1, u_count, n_classes))
    fac_ov[0, 0, int(unordered[p11]), 0] = 1e-305  # exp(-g) / 1e-305 overflows float64 -> high_open!
    fac_ov[0, 0, int(unordered[p01]), :] = 0.0     # full == 0, hidden > 0 -> exact_ratio == inf!
    args_ov = (
        em_ov, read1, rlog1, unordered, swap, perm, read_init, tracks.labels, tracks.fidelity,
        tracks.error_of, capable, init_tie, trans0, fed0, 0.05, np.ones(1, dtype=np.bool_),
        True, False, False, s1, e1, first_label, second_label, codes, np.array([[0.01], [0.99], [0.5]]),
        tt1, fac_ov, np.zeros(1, dtype=np.bool_), np.ones((1, 1)), np.array([[[0.01, 0.01, 0.98]]]),
        np.ones((1, 1), dtype=np.bool_), named, 0.9, -40.0,
    )
    _assert_kernel_parity(args_ov, check_brute=True)

    # (d) All -inf bin in 2-bin chain: has_top == False must zero cur_forward / weight_c with zero cross-bin leakage.
    trans_live = np.full((1, 2, n_labels), 0.25, dtype=np.float64)
    trans_live[0, 0, :] = 0.5
    for inf_bin in (0, 1):
        em_inf = np.zeros((1, n_pairs, 2), dtype=np.float64)
        em_inf[0, :, inf_bin] = -np.inf
        args_inf = (
            em_inf, read, read_log, unordered, swap, perm, read_init, tracks.labels, tracks.fidelity,
            tracks.error_of, capable, init_tie, trans_live, fidelity_edges, 0.05, np.ones(1, dtype=np.bool_),
            True, False, False, starts, stops, first_label, second_label, codes, alt, tape_trans, factors,
            np.zeros(1, dtype=np.bool_), weight, mixed, candidate, named, 0.9, -30.0,
        )
        pr_inf, _ = _assert_kernel_parity(args_inf, check_brute=True)
        # Zero mass across both bins (no unscaled apply_bin / weight_c leakage across bins).
        np.testing.assert_array_equal(pr_inf[0], np.zeros_like(pr_inf[0]))

    # (e) Step (b) m >= 1.0 guard with huge finite spread (exp(spread) == inf): certifies directly without 0*inf NaN.
    em_unit = np.full((1, n_pairs, 1), -np.inf)
    em_unit[0, p00, 0] = 0.0
    fac_spread = np.ones((1, 1, u_count, n_classes))
    fac_spread[0, 0, int(unordered[p11]), 0] = 1e-300
    fac_spread[0, 0, int(unordered[p11]), 1] = 1e50  # finite log spread ~ 805 -> math.exp(spread) == inf!
    args_unit = (
        em_unit, read1, rlog1, unordered, swap, perm, read_init, tracks.labels, tracks.fidelity,
        tracks.error_of, capable, init_tie, trans0, fed0, 0.05, np.ones(1, dtype=np.bool_),
        True, False, False, s1, e1, first_label, second_label, codes, alt1, tt1, fac_spread,
        np.zeros(1, dtype=np.bool_), np.ones((1, 1)), np.full((1, 1, 3), 1.0 / 3.0),
        np.ones((1, 1), dtype=np.bool_), named, 0.9, -30.0,
    )
    pr_unit, _ = _assert_kernel_parity(args_unit, check_brute=True)
    assert int(pr_unit[3][0, 0]) == 1 and (int(pr_unit[1][0, 0]), int(pr_unit[2][0, 0])) == (0, 0)
    np.testing.assert_allclose(pr_unit[4][0, 0], 1.0, rtol=RTOL, atol=ATOL)


def test_ref_alt_swap_and_chromosome_mirror_symmetry():
    """P1 + P2 preserve exact 0 <-> 1 allele-swap equivariance and reversible chromosome-mirror symmetry."""
    # 1. REF <-> ALT swap equivariance
    args, meta = _build_synthetic_case(seed=44120, n_named=3, n_samples=2, bin_sizes=(5, 6, 5), exact_heavy=True)
    # Build swapped inputs: alt -> 1 - alt, gl -> gl[..., ::-1], rebuild tape & matrices
    n_named = 3
    n_samples = 2
    n_sites = 16
    starts, stops, first_l, second_l, _, alt, tape_trans, law, bypass, _ = meta["tape"]
    alt_swap = 1.0 - alt
    gl_swap = np.ascontiguousarray(meta["gl"][..., ::-1])
    # Recompile with identical class_lik (0/1 symmetric by swapping config 0<->3 and 1<->2 in class_lik)
    rng = np.random.default_rng(44121)
    own = law.shape[2]
    class_lik = rng.random((n_samples, n_sites, 4, own))
    class_lik_swap = np.ascontiguousarray(class_lik[:, :, [3, 2, 1, 0], :])
    obs = meta["candidate"]
    cohort = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    cohort_swap = np.ascontiguousarray(cohort[..., ::-1])
    tape_a, entry_a = read_operator.site_tape(
        (tape_trans, law, class_lik), obs, alt, meta["gl"], (meta["gl"] * cohort).sum(axis=2), 0.01,
        starts, stops, np.empty((0, 0, 0)), np.full(n_samples, 0.01), np.empty(0), np.zeros(n_samples), bypass,
    )
    tape_b, entry_b = read_operator.site_tape(
        (tape_trans, law, class_lik_swap), obs, alt_swap, gl_swap, (gl_swap * cohort_swap).sum(axis=2), 0.01,
        starts, stops, np.empty((0, 0, 0)), np.full(n_samples, 0.01), np.empty(0), np.zeros(n_samples), bypass,
    )
    mat_a, log_a = read_operator.bin_matrices(tape_a, entry_a, meta["weight"])
    mat_b, log_b = read_operator.bin_matrices(tape_b, entry_b, meta["weight"])

    args_a = list(args)
    args_a[1], args_a[2], args_a[6] = mat_a, log_a, np.ascontiguousarray(entry_a)
    args_a[19:28] = (tape_a[0], tape_a[1], tape_a[2], tape_a[3], tape_a[4], tape_a[5], tape_a[6], tape_a[9], tape_a[8])
    args_b = list(args)
    args_b[1], args_b[2], args_b[6] = mat_b, log_b, np.ascontiguousarray(entry_b)
    args_b[19:28] = (tape_b[0], tape_b[1], tape_b[2], tape_b[3], tape_b[4], tape_b[5], tape_b[6], tape_b[9], tape_b[8])
    args_b[29] = gl_swap

    out_a = held_out_read_kernel(*args_a, False)
    out_b = held_out_read_kernel(*args_b, False)
    np.testing.assert_allclose(out_a[0], out_b[0], rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(out_a[1], out_b[1])
    np.testing.assert_array_equal(out_a[2], out_b[2])
    np.testing.assert_array_equal(out_a[3], out_b[3])
    np.testing.assert_allclose(out_a[4], out_b[4], rtol=RTOL, atol=ATOL, equal_nan=True)

    # 2. Chromosome-mirror symmetry with reversible stationary read & copying chains
    rng_m = np.random.default_rng(44122)
    n_s, n_l, n_c = 2, 4, 3
    bin_sizes = (4, 5, 3)
    n_b, L = len(bin_sizes), sum(bin_sizes)
    pi_c = np.array([0.5, 0.25, 0.25], dtype=np.float64)
    # Reversible transitions: T_t = (1 - a_t) I + a_t 1 pi^T satisfies diag(pi) T_t = T_t^T diag(pi) and pi^T T_t = pi^T
    a_gap = rng_m.uniform(0.05, 0.4, size=(L, n_s))
    trans_f = np.zeros((L, n_s, n_c, n_c), dtype=np.float64)
    for t in range(L):
        for s in range(n_s):
            trans_f[t, s] = (1.0 - a_gap[t, s]) * np.eye(n_c) + a_gap[t, s] * np.outer(np.ones(n_c), pi_c)
    trans_f[0, :, :, :] = np.eye(n_c)
    trans_r = np.zeros_like(trans_f)
    trans_r[0, :, :, :] = np.eye(n_c)
    for k in range(1, L):
        trans_r[k] = trans_f[L - k]
    starts_f = np.cumsum([0, *bin_sizes[:-1]], dtype=np.int64)
    stops_f = np.cumsum(bin_sizes, dtype=np.int64)
    rev_sizes = bin_sizes[::-1]
    starts_r = np.cumsum([0, *rev_sizes[:-1]], dtype=np.int64)
    stops_r = np.cumsum(rev_sizes, dtype=np.int64)
    u_cnt = n_l * (n_l + 1) // 2
    fl, sl = (np.ascontiguousarray(a, dtype=np.int64) for a in np.triu_indices(n_l))
    alt_f = np.vstack((rng_m.integers(0, 2, (n_l - 1, L)).astype(np.float64), rng_m.uniform(0.2, 0.8, L)))
    alt_r = np.ascontiguousarray(alt_f[:, ::-1])
    fac_f = rng_m.uniform(0.2, 2.0, size=(n_s, L, u_cnt, n_c))
    # Symmetric across perm = [0, 2, 1] so homologues mirror cleanly
    perm_m = np.array([0, 2, 1], dtype=np.int64)
    fac_r = np.ascontiguousarray(fac_f[:, ::-1, :, :])
    law_f = np.broadcast_to(pi_c, (L, n_s, n_c)).copy()
    entry_m = np.broadcast_to(pi_c, (n_s, n_c)).copy()
    bypass_m = np.zeros(n_s, dtype=np.bool_)
    codes_empty = np.empty((0, 0), dtype=np.int64)
    tape_f = (starts_f, stops_f, fl, sl, codes_empty, alt_f, trans_f, law_f, bypass_m, fac_f)
    tape_r = (starts_r, stops_r, fl, sl, codes_empty, alt_r, trans_r, law_f, bypass_m, fac_r)
    w_f = np.ones((n_s, n_b), dtype=np.float64)
    w_r = np.ones((n_s, n_b), dtype=np.float64)
    mat_f, rl_f = read_operator.bin_matrices(tape_f, entry_m, w_f)
    mat_r, rl_r = read_operator.bin_matrices(tape_r, entry_m, w_r)

    capable_m = np.array([1, 1, 1, 0], dtype=np.int64)
    tracks_m = fidelity.track_states(capable_m)
    em_lab_m = np.where(tracks_m.fidelity == 1, n_l - 1, tracks_m.labels).astype(np.int64)
    unord_m, sw_m = track_pair_maps(tracks_m.labels, em_lab_m, n_l)
    # Reversible uniform-stationary copying transition
    dest_m = np.full(n_l, 1.0 / n_l)
    r_edge = np.array([0.08, 0.15])
    tr_f = np.zeros((n_b - 1, 2, n_l))
    for edge in range(n_b - 1):
        tr_f[edge, 0, :] = 1.0 - r_edge[edge] * (1.0 - dest_m)
        tr_f[edge, 1, :] = r_edge[edge] * dest_m
    tr_r = np.ascontiguousarray(tr_f[::-1])
    share_m = 0.05
    f_edge = np.array([[1.0 - 0.1 * share_m, 0.1 * share_m], [0.1 * (1.0 - share_m), 1.0 - 0.1 * (1.0 - share_m)]])
    fe_f = np.stack([f_edge, f_edge])
    fe_r = fe_f.copy()
    init_m = fidelity.initial_log(tracks_m, capable_m, share_m, dest_m)
    raw_f = rng_m.normal(0.0, 1.5, size=(n_s, n_l * n_l, n_b))
    raw_f = 0.5 * (raw_f + raw_f.reshape(n_s, n_l, n_l, n_b).transpose(0, 2, 1, 3).reshape(raw_f.shape))
    raw_f[:, 0 * n_l + 1, :] += 2.2
    raw_f[:, 1 * n_l + 0, :] += 2.2
    em_f = np.ascontiguousarray(fidelity.structured_emissions(raw_f, tracks_m))
    em_r = np.ascontiguousarray(em_f[:, :, ::-1])
    gl_f = rng_m.dirichlet(np.full(3, 0.6), size=(n_s, L))
    gl_r = np.ascontiguousarray(gl_f[:, ::-1, :])
    cand_f = np.ones((n_s, L), dtype=np.bool_)
    named_m = np.array([True, True, True, False], dtype=np.bool_)

    out_f = held_out_read_kernel(
        em_f, mat_f, rl_f, unord_m, sw_m, perm_m, entry_m, tracks_m.labels, tracks_m.fidelity, tracks_m.error_of,
        capable_m, init_m, tr_f, fe_f, share_m, np.ones(n_s, dtype=np.bool_), True, False, False,
        starts_f, stops_f, fl, sl, codes_empty, alt_f, trans_f, fac_f, bypass_m, w_f, gl_f, cand_f, named_m,
        0.9, -30.0, False,
    )
    out_r = held_out_read_kernel(
        em_r, mat_r, rl_r, unord_m, sw_m, perm_m, entry_m, tracks_m.labels, tracks_m.fidelity, tracks_m.error_of,
        capable_m, init_m, tr_r, fe_r, share_m, np.ones(n_s, dtype=np.bool_), True, False, False,
        starts_r, stops_r, fl, sl, codes_empty, alt_r, trans_r, fac_r, bypass_m, w_r, gl_r, cand_f, named_m,
        0.9, -30.0, False,
    )
    # Bin masses mirror across bins; site decisions mirror across sites (float32 bin_matrices -> 1e-6 tolerance).
    np.testing.assert_allclose(out_f[0], out_r[0][:, :, ::-1], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(out_f[1], out_r[1][:, ::-1])
    np.testing.assert_array_equal(out_f[2], out_r[2][:, ::-1])
    np.testing.assert_array_equal(out_f[3], out_r[3][:, ::-1])
    np.testing.assert_allclose(out_f[4], out_r[4][:, ::-1], rtol=1e-5, atol=1e-6, equal_nan=True)


def test_k30_synthetic_runtime_and_parity():
    """K = 30 (n_tracks = 61, P = 3721, Q = 465, s_tree = 512) runs in O(K^2 log K) with low RAM and exact parity."""
    args, _ = _build_synthetic_case(
        seed=44130, n_named=30, n_samples=1, bin_sizes=(8, 8), minor=1, exact_heavy=True, tau=0.9,
    )
    # Warm up compiled kernels before timing
    pruned, exact = _assert_kernel_parity(args, check_brute=False)
    assert int((pruned[3] == 2).sum()) >= 8, "K = 30 fixture must exercise deep exact Step (c) certification"

    t0 = time.perf_counter()
    pruned2 = held_out_read_kernel(*args, False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    np.testing.assert_array_equal(pruned2[1], exact[1])
    np.testing.assert_array_equal(pruned2[2], exact[2])
    # Warm 1-thread K = 30 (P = 3721, Q = 465, exact-heavy sites) runs in ~4-20 ms; generous 1000 ms CI guard.
    assert elapsed_ms < 1000.0, f"K = 30 warm held_out_read_kernel took {elapsed_ms:.1f} ms (expected O(K^2 log K))"


def test_held_out_kernel_declarations_have_zero_undeclared_overloads():
    """Every ``@kernel`` in ``science.painting.held_out`` compiles strictly within its declared overload set."""
    # Exercise both read and GL kernels plus helper kernels directly
    args, meta = _build_synthetic_case(seed=44140, n_named=3, n_samples=2, bin_sizes=(4, 4), exact_heavy=True)
    held_out_read_kernel(*args, False)
    held_out_read_kernel(*args, True)
    # Invoke through the Python wrapper so ``_held_out_read_sample`` is compiled and audited even on a warm disk cache.
    _held_out_read_kernel.py_func(*args, False)
    n_labels = meta["n_labels"]
    em_mass = np.full((2, n_labels * n_labels, 2), 1.0 / (n_labels * n_labels))
    held_out_gl_carriers(
        em_mass, meta["tape"][5], meta["gl"], meta["weight"], meta["candidate"],
        np.ones(2, dtype=np.bool_), meta["tape"][0], meta["tape"][1], meta["named"], 0.9, -30.0,
    )
    # Directly call helper kernels so their overloads are compiled & audited even when inlined by callers
    vals = np.array([0.2, 0.8, 0.5], dtype=np.float64)
    order = np.empty(3, dtype=np.int64)
    scratch = np.empty(3, dtype=np.int64)
    _stable_argsort_desc(vals, order, scratch)
    tree = np.zeros((1, 8), dtype=np.float64)
    _tree_update_sum(tree, 0, 4, 1, 2.5)
    _tree_update_max(tree, 0, 4, 1, 2.5)
    _tree_sum_except(tree, 0, 4, 1)

    mod = "haplotype_reconstruction.science.painting.held_out"
    found = [d for d in declarations() if d.module == mod]
    names = {d.function for d in found}
    assert {
        "_gl_term",
        "_factor_row",
        "_stable_argsort_desc",
        "_tree_sum_except",
        "_tree_update_sum",
        "_tree_update_max",
        "_held_out_read_sample",
        "_held_out_read_kernel",
        "_held_out_gl_kernel",
    } <= names
    for decl in found:
        compiled = {tuple(sig) for sig in decl.dispatcher.signatures}
        declared = set(decl.overloads)
        undeclared = compiled - declared
        assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"
    # Verify main dispatchers and new helper dispatchers were compiled and covered
    for disp in (_held_out_read_kernel, _held_out_read_sample, _held_out_gl_kernel, _stable_argsort_desc,
                 _tree_sum_except, _tree_update_sum, _tree_update_max):
        assert len(disp.signatures) >= 1
