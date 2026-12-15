"""Diplotype and site exchanges on a refined component.

Owns the move's candidates (maximum-path painting, locked runs, anchors), the exchange row, the copy predicate and
the sequential acceptance by the refinement's exact objective. No storage, clocks or scheduling: the stage supplies
the engine that scores a panel (stages.assembly.exchange).
Method: docs/methods/founder_refinement.md#diplotype-exchange.

Why. A founder row is a path through the prepared rows of its blocks. When every carrier of a rare haplotype
carries it with the same partner, a block's genotype data fix the carriers' diplotype but not its split into two
rows, and block stages may hold a split that reuses the wrong neighbour. No path through the existing prepared rows
is the other split; this move builds it.

The move, on one component after its last refinement fit:

1. Paint: every sample's maximum path under the refinement objective F over unordered founder pairs (paint; the
   objective's site terms and map-derived switch costs; canonical ties).
2. Locked runs: row v is locked to u on a maximal run of sites where every sample whose path uses v is in the
   state {u, v}, u != v. Its carriers are the samples that use v anywhere in the run. The run is also offered
   extended: the maximal interval containing it on which some carrier uses v and every carrier using v is in
   {u, v}, with the same carriers. Samples outside the carriers are not read, so one sample whose maximum path
   takes v with another partner (often by a near tie) cannot hide the whole stretch from the search; step 6 still
   charges that sample's loss in full and takes positive evidence from the carriers only.
3. Anchors: every founder w (not u, not v) that a sample using v at an end of the run pairs with v at the
   neighbouring site outside it; an extended run also keeps its strict run's anchors. One candidate per anchor: up
   to min(K - 2, 2 x carriers) per strict run and K - 2 per extended run (the samples at its ends need not be
   carriers); an extended candidate equal to an earlier one is dropped.
4. Exchange row X on the run's objective sites: X = v where u = v; X = 1 - w where u != v; uncalled where a needed
   call is missing. Where u != v the pair {w, X} has the dosage of {u, v}; where u = v != w it is one dose off and the
   exact objective charges it. No allele is estimated from evidence (PreparedPanel.inference stays free of feedback).
5. Copy predicate: X is compatible with a founder row k when no objective site of the run has X and k both called
   and different. A candidate whose X is compatible with ANY of the K rows (v and non-partner rows included) is a
   copy and is never scored: it would put no new called allele content into the panel on the run. Missing calls
   never make X new.
6. Every non-copy candidate must improve the cohort objective, including after deleting its most-gaining sample.
   Its carrier-backed gain must cover the conditional edit cost and remain positive after deleting the strongest
   carrier (shared_exchange_support). Each comparison uses the same acceptance quantum. Commit the largest passing
   cohort gain, breaking ties by (v, start, stop, w), then repaint and derive the candidates again.

An accepted X becomes one appended prepared row in each block of its run: the source row (the row v's path held)
on all four published fields outside the run's sites, X inside. Outside the run an uncalled allele of the appended
row is the SAME latent allele as the source row's (latent identity, component_workspace.coded_leaf), so the
objective's unknown-allele classes there are those of the source row.

Cost per round: one painting O(S L K^2); candidates are at most K locked runs per site, each with at most one
extended run, times A anchors, A <= K - 2; an extended run reads its carriers' states outward from the
strict run to the first site that fails, O(carriers x its length). Each candidate is scored over the whole component
by the refinement engine, O(S L K^2). Exact scoring over the run with boundary messages would remove one factor L and
is not built. Measured on 188 simulated contigs of 17 designs (K 6 to 16), the extended runs raise the scored
candidates from 165 to 857 (x5.2); a pass takes 0.1 to 6 s on 24 threads. Every sample is scored for every
candidate (no carrier-only shortcut). Uncalled alleles are coded in int16 as -2 - row (LEAF_ROW_CAPACITY rows per
block): trial panels are built in batches that respect it, and a committed row that would exceed it raises.

Site exchange prices suffix transpositions by joining forward and backward max-path messages. A trial exchanges
two founder paths from its cut onward, building two prepared rows for an interior cut. The exact score must improve
with and without the strongest sample. See docs/methods/founder_refinement.md#site-exchange.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from numba import get_num_threads, prange

from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.science.shared.emissions import (
    predictive_likelihood,
    robust_log_likelihood,
)

from .parameters import (
    EXCHANGE_PAINT_TIE_TOL as _PAINT_TIE_TOL,
    SITE_EXCHANGE_COARSE_SNAP_REL as _COARSE_SNAP_REL,
    SITE_EXCHANGE_GAIN_BATCH_BYTES as _SITE_GAIN_BATCH_BYTES,
    SITE_EXCHANGE_MAX_COARSE_MORGANS,
    SITE_EXCHANGE_MAX_COARSE_SITES,
    SITE_EXCHANGE_PRICE_CHUNK_BYTES as _SITE_PRICE_CHUNK_BYTES,
    SITE_EXCHANGE_SHORTLIST_PER_FOUNDER,
)
from .refinement.component_workspace import LEAF_ROW_CAPACITY, coded_leaf, frozen
from .refinement.gains import exchange_pairs, pair_index
from .refinement.objective import pair_code7, pair_dosages, transition, unordered_pairs
from .refinement.parameters import ACCEPTANCE_GAIN_FLOOR, DEFAULT_RESET_RATE
from .refinement.reductions import panel_objective
from .refinement.window import gap_cost, informative_at


def _mirror_row_order(haps: np.ndarray) -> np.ndarray:
    """int64[K] permutation ordering founder rows by mirror-invariant ``(min(fwd, rev), max(fwd, rev))`` bytes.

    Exact mirror-image pairs (``h1 == h0[::-1]``) intentionally share the same key because reversing the chromosome
    is indistinguishable from swapping the two rows.
    """
    arr = np.asarray(haps, dtype="<i2")
    keys = []
    for k in range(arr.shape[0]):
        fwd = arr[k].tobytes()
        rev = arr[k, ::-1].tobytes()
        keys.append((fwd, rev) if fwd <= rev else (rev, fwd))
    return np.asarray(sorted(range(arr.shape[0]), key=keys.__getitem__), dtype=np.int64)


def _row_mirror_digest(row: np.ndarray) -> bytes:
    """Mirror-invariant SHA-256 digest of one 1-D int8 allele row."""
    arr = np.ascontiguousarray(row, dtype=np.int8)
    fwd = arr.tobytes()
    rev = arr[::-1].tobytes()
    return hashlib.sha256((fwd + rev) if fwd <= rev else (rev + fwd)).digest()


def _panel_mirror_digest(row_digests: Sequence[bytes]) -> bytes:
    """Row-order- and mirror-invariant SHA-256 digest of a collection of row digests."""
    return hashlib.sha256(b"".join(sorted(row_digests))).digest()


def _pair_swap_mirror_digest(haps_kept: np.ndarray, a: int, b: int, obj_cut: int) -> bytes:
    """Mirror- and row-order-invariant digest of the two founder rows produced by swapping (a, b) at ``obj_cut``."""
    ra = np.concatenate((haps_kept[a, :obj_cut], haps_kept[b, obj_cut:]))
    rb = np.concatenate((haps_kept[b, :obj_cut], haps_kept[a, obj_cut:]))
    return _panel_mirror_digest((_row_mirror_digest(ra), _row_mirror_digest(rb)))


@kernel(overloads="f32[1]:ro, f64[1]", cache=True, inline="always")
def _site_terms(likelihood, terms):
    """Robust log terms of the seven pair classes at one informative objective site."""
    p0, p1, p2 = np.float64(likelihood[0]), np.float64(likelihood[1]), np.float64(likelihood[2])
    for code in range(7):
        terms[code] = robust_log_likelihood(predictive_likelihood(p0, p1, p2, code))


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _lex_cmp_path(a, rev_a, b, rev_b):
    """Lexicographic comparison (-1, 0, 1) of int16 1-D paths ``a`` and ``b`` (optionally read in reverse)."""
    n = len(a)
    for i in range(n):
        va = a[n - 1 - i] if rev_a else a[i]
        vb = b[n - 1 - i] if rev_b else b[i]
        if va != vb:
            return -1 if va < vb else 1
    return 0


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _prefer_second_path(p1, p2):
    """True when ``p2`` has strictly smaller mirror-invariant key ``(min(p, p[::-1]), max(p, p[::-1]))`` than ``p1``."""
    r1 = _lex_cmp_path(p1, True, p1, False) < 0
    r2 = _lex_cmp_path(p2, True, p2, False) < 0
    c = _lex_cmp_path(p2, r2, p1, r1)
    if c != 0:
        return c < 0
    return _lex_cmp_path(p2, not r2, p1, not r1) < 0


@kernel(
    overloads="f64[1]*6, i64[1], b[1], i16[2]:ro, i16[1], i64, f64[1], f64, b, b, i16[2], i64",
    cache=True, nogil=True,
)
def _viterbi_step(
    score, new, best_of, tol_of, one_of, tol_one_of, arg_of, tie_of,
    haps, hf, f, e,
    c, check_ties, write_back,
    seg_back, back_row,
):
    """One unordered-pair Viterbi transition + emission step; returns True iff a tie occurred (when check_ties)."""
    founders = len(best_of)
    pairs = len(score)
    for a in range(founders):
        best_of[a] = -np.inf
        arg_of[a] = -1
        tie_of[a] = False
    overall = -np.inf
    overall_arg = -1
    overall_tie = False
    z = 0
    for a in range(founders):
        for b in range(a, founders):
            value = score[z]
            if value > best_of[a]:
                best_of[a] = value
            if value > best_of[b]:
                best_of[b] = value
            if value > overall:
                overall = value
            z += 1
    for a in range(founders):
        ba = best_of[a]
        tol_of[a] = _PAINT_TIE_TOL * (1.0 + abs(ba)) if np.isfinite(ba) else 0.0
        oa = ba - c
        one_of[a] = oa
        tol_one_of[a] = _PAINT_TIE_TOL * (1.0 + abs(oa)) if np.isfinite(oa) else 0.0
    tol_ov = _PAINT_TIE_TOL * (1.0 + abs(overall)) if np.isfinite(overall) else 0.0
    z = 0
    for a in range(founders):
        ba = best_of[a]
        ta = tol_of[a]
        for b in range(a, founders):
            value = score[z]
            if value >= ba - ta:
                if arg_of[a] < 0:
                    arg_of[a] = z
                elif check_ties:
                    tie_of[a] = True
            if b != a:
                if value >= best_of[b] - tol_of[b]:
                    if arg_of[b] < 0:
                        arg_of[b] = z
                    elif check_ties:
                        tie_of[b] = True
            if value >= overall - tol_ov:
                if overall_arg < 0:
                    overall_arg = z
                elif check_ties:
                    overall_tie = True
            z += 1
    all_called = True
    for a in range(founders):
        ha = haps[a, f]
        hf[a] = ha
        if ha < 0:
            all_called = False
    two_v = overall - 2.0 * c
    z = 0
    for a in range(founders):
        ha = hf[a]
        one_a = one_of[a]
        tol_one_a = tol_one_of[a]
        arg_a = arg_of[a]
        tie_a = tie_of[a]
        for b in range(a, founders):
            stay_v = score[z]
            if b == a:
                one_v = one_a
                one_source = arg_a
                one_tied = tie_a
            else:
                one_b = one_of[b]
                if one_a >= one_b:
                    one_max = one_a
                    tol_one = tol_one_a
                else:
                    one_max = one_b
                    tol_one = tol_one_of[b]
                if np.isfinite(one_max) and abs(one_a - one_b) <= tol_one:
                    one_v = one_max
                    one_source = arg_a if arg_a <= arg_of[b] else arg_of[b]
                    one_tied = True
                elif one_a >= one_b:
                    one_v = one_a
                    one_source = arg_a
                    one_tied = tie_a
                else:
                    one_v = one_b
                    one_source = arg_of[b]
                    one_tied = tie_of[b]
            top_v = stay_v
            if one_v > top_v:
                top_v = one_v
            if two_v > top_v:
                top_v = two_v
            tol_top = _PAINT_TIE_TOL * (1.0 + abs(top_v)) if np.isfinite(top_v) else 0.0
            stay_ok = stay_v >= top_v - tol_top
            one_ok = one_v >= top_v - tol_top
            two_ok = two_v >= top_v - tol_top
            is_tied = False
            if stay_ok:
                source = z
                if check_ties and (one_ok or two_ok):
                    is_tied = True
            elif one_ok:
                source = one_source
                if check_ties and (two_ok or one_tied):
                    is_tied = True
            else:
                source = overall_arg
                if check_ties and overall_tie:
                    is_tied = True
            code = ha + hf[b] if all_called else pair_code7(ha, hf[b])
            new[z] = top_v + e[code]
            if write_back:
                seg_back[back_row, z] = -(source + 1) if is_tied else source
            z += 1
    for z in range(pairs):
        score[z] = new[z]


@kernel(overloads="i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro", parallel=True, nogil=True, cache=True)
def _paint_viterbi(haps, evidence, kept, hazards):
    """int16 (S, L): maximum-path unordered founder-pair states under the refinement objective with exact
    chromosome-mirror-symmetric tie breaking and symmetric uninformative-gap interpolation.

    Uses adaptive ``O(sqrt(L))`` checkpointed traceback (``step = max(256, isqrt(count))``) so per-thread
    memory stays ``O(sqrt(L) * K^2)`` (<0.5 GB total across 76 threads even at K=30, L=1M) while producing
    bit-identical Viterbi paths (A14-B04, A14-P04).
    """
    founders, sites = haps.shape
    samples = evidence.shape[0]
    pairs = founders * (founders + 1) // 2
    first, second = unordered_pairs(founders)
    states = np.full((samples, sites), -1, np.int16)
    if sites == 0 or founders == 0 or samples == 0:
        return states
    log_k = np.log(float(founders))
    one_minus_inv_k = 1.0 - 1.0 / founders
    adj_step_cost = np.empty(sites, np.float64)
    adj_step_cost[0] = np.inf
    for f in range(1, sites):
        rho = -np.expm1(-hazards[f])
        if rho <= 0.0:
            adj_step_cost[f] = np.inf
        elif rho >= 1.0:
            adj_step_cost[f] = 0.0
        else:
            adj_step_cost[f] = np.log1p(-rho * one_minus_inv_k) - np.log(rho) + log_k
    for s in prange(samples):
        active = np.empty(sites, np.int32)
        step_cost = np.empty(sites, np.float64)
        count = 0
        mass = 0.0
        for f in range(sites):
            if count > 0:
                mass += hazards[f]
            if not informative_at(evidence, kept, s, f):
                continue
            active[count] = f
            if count == 0:
                step_cost[0] = np.inf
            elif f == active[count - 1] + 1:
                step_cost[count] = adj_step_cost[f]
            else:
                rho = -np.expm1(-mass)
                if rho <= 0.0:
                    step_cost[count] = np.inf
                elif rho >= 1.0:
                    step_cost[count] = 0.0
                else:
                    step_cost[count] = np.log1p(-rho * one_minus_inv_k) - np.log(rho) + log_k
            mass = 0.0
            count += 1
        if count == 0:
            continue

        step = int(math.sqrt(float(count)))
        if step < 256:
            step = 256
        direct = count <= step
        n_ckpt = 1 if direct else (count - 1) // step + 1
        seg_len = count if direct else step + 1
        ckpt = np.empty((n_ckpt, pairs), np.float64)
        seg_back = np.empty((seg_len, pairs), np.int16)
        score = np.zeros(pairs, np.float64)
        new = np.empty(pairs, np.float64)
        best_of = np.empty(founders, np.float64)
        tol_of = np.empty(founders, np.float64)
        one_of = np.empty(founders, np.float64)
        tol_one_of = np.empty(founders, np.float64)
        arg_of = np.empty(founders, np.int64)
        tie_of = np.zeros(founders, np.bool_)
        hf = np.empty(founders, np.int16)
        e = np.empty(7, np.float64)
        had_tie = False
        t_true = np.bool_(True)
        t_false = np.bool_(False)
        do_write = np.bool_(direct)

        # Forward Viterbi pass (checkpointing scores every ``step`` informative sites when count > step).
        f0 = np.int64(active[0])
        _site_terms(evidence[s, f0], e)
        for a in range(founders):
            hf[a] = haps[a, f0]
        z = 0
        for a in range(founders):
            ha = hf[a]
            for b in range(a, founders):
                val = e[pair_code7(ha, hf[b])]
                score[z] = val
                if direct:
                    seg_back[0, z] = z
                else:
                    ckpt[0, z] = val
                z += 1
        for idx in range(1, count):
            f = np.int64(active[idx])
            _site_terms(evidence[s, f], e)
            _viterbi_step(
                score, new, best_of, tol_of, one_of, tol_one_of, arg_of, tie_of,
                haps, hf, f, e, step_cost[idx], do_write, do_write,
                seg_back, np.int64(idx if direct else 0),
            )
            if not direct and idx % step == 0:
                c_idx = idx // step
                for z in range(pairs):
                    ckpt[c_idx, z] = score[z]

        end_max = -np.inf
        for z in range(pairs):
            if score[z] > end_max:
                end_max = score[z]
        fwd_end_max = end_max
        tol_end = _PAINT_TIE_TOL * (1.0 + abs(end_max)) if np.isfinite(end_max) else 0.0
        state = -1
        for z in range(pairs):
            if score[z] >= end_max - tol_end:
                if state < 0:
                    state = z
                else:
                    had_tie = True
        path_fwd = np.empty(count, np.int16)
        cur = state
        if direct:
            for idx in range(count - 1, -1, -1):
                path_fwd[idx] = cur
                raw = int(seg_back[idx, cur])
                if raw < 0:
                    had_tie = True
                    cur = -(raw + 1)
                else:
                    cur = raw
        else:
            for c_idx in range(n_ckpt - 1, -1, -1):
                seg_start = c_idx * step
                seg_end = seg_start + step
                if seg_end >= count:
                    seg_end = count - 1
                if seg_end > seg_start:
                    for z in range(pairs):
                        score[z] = ckpt[c_idx, z]
                    for idx in range(seg_start + 1, seg_end + 1):
                        f = np.int64(active[idx])
                        _site_terms(evidence[s, f], e)
                        _viterbi_step(
                            score, new, best_of, tol_of, one_of, tol_one_of, arg_of, tie_of,
                            haps, hf, f, e, step_cost[idx], t_true, t_true,
                            seg_back, np.int64(idx - seg_start),
                        )
                    for idx in range(seg_end, seg_start, -1):
                        path_fwd[idx] = cur
                        raw = int(seg_back[idx - seg_start, cur])
                        if raw < 0:
                            had_tie = True
                            cur = -(raw + 1)
                        else:
                            cur = raw
            path_fwd[0] = cur

        # Only when a tie occurred on a multi-site sample: run checkpointed reversed Viterbi and pick symmetrically.
        if had_tie and count >= 2:
            f_last = np.int64(active[count - 1])
            _site_terms(evidence[s, f_last], e)
            for a in range(founders):
                hf[a] = haps[a, f_last]
            z = 0
            for a in range(founders):
                ha = hf[a]
                for b in range(a, founders):
                    val = e[pair_code7(ha, hf[b])]
                    score[z] = val
                    if direct:
                        seg_back[count - 1, z] = z
                    else:
                        ckpt[0, z] = val
                    z += 1
            for pos in range(1, count):
                idx = count - 1 - pos
                f = np.int64(active[idx])
                _site_terms(evidence[s, f], e)
                _viterbi_step(
                    score, new, best_of, tol_of, one_of, tol_one_of, arg_of, tie_of,
                    haps, hf, f, e, step_cost[idx + 1], t_false, do_write,
                    seg_back, np.int64(idx if direct else 0),
                )
                if not direct and pos % step == 0:
                    c_idx = pos // step
                    for z in range(pairs):
                        ckpt[c_idx, z] = score[z]
            end_max = -np.inf
            for z in range(pairs):
                if score[z] > end_max:
                    end_max = score[z]
            tol_end = _PAINT_TIE_TOL * (1.0 + abs(end_max)) if np.isfinite(end_max) else 0.0
            state_b = 0
            for z in range(pairs):
                if score[z] >= end_max - tol_end:
                    state_b = z
                    break
            path_bwd = np.empty(count, np.int16)
            cur = state_b
            if direct:
                for idx in range(count):
                    path_bwd[idx] = cur
                    cur = int(seg_back[idx, cur])
            else:
                for c_idx in range(n_ckpt - 1, -1, -1):
                    seg_start = c_idx * step
                    seg_end = seg_start + step
                    if seg_end >= count:
                        seg_end = count - 1
                    if seg_end > seg_start:
                        for z in range(pairs):
                            score[z] = ckpt[c_idx, z]
                        for pos in range(seg_start + 1, seg_end + 1):
                            idx = count - 1 - pos
                            f = np.int64(active[idx])
                            _site_terms(evidence[s, f], e)
                            _viterbi_step(
                                score, new, best_of, tol_of, one_of, tol_one_of, arg_of, tie_of,
                                haps, hf, f, e, step_cost[idx + 1], t_false, t_true,
                                seg_back, np.int64(pos - seg_start),
                            )
                        for pos in range(seg_end, seg_start, -1):
                            idx = count - 1 - pos
                            path_bwd[idx] = cur
                            cur = int(seg_back[pos - seg_start, cur])
                path_bwd[count - 1] = cur
            if (
                _lex_cmp_path(path_fwd, False, path_bwd, False) != 0
                and _lex_cmp_path(path_fwd, False, path_bwd, True) == 0
            ):
                # Exact mirror-image ties (path_bwd == path_fwd[::-1] != path_fwd) share identical
                # (min(p, p[::-1]), max(p, p[::-1])) keys. Splice at the midpoint into the two
                # palindromic paths q1, q2 (whose summed score is >= S(p_fwd) + S(p_bwd)), verify
                # optimality in Numba, and pick min(q1, q2) lexicographically.
                mid = count // 2
                q1 = np.empty(count, np.int16)
                q2 = np.empty(count, np.int16)
                for idx in range(mid):
                    q1[idx] = path_fwd[idx]
                    q2[idx] = path_bwd[idx]
                for idx in range(mid, count):
                    q1[idx] = path_bwd[idx]
                    q2[idx] = path_fwd[idx]
                f0 = np.int64(active[0])
                _site_terms(evidence[s, f0], e)
                z1 = np.int64(q1[0])
                z2 = np.int64(q2[0])
                s_q1 = e[pair_code7(haps[first[z1], f0], haps[second[z1], f0])]
                s_q2 = e[pair_code7(haps[first[z2], f0], haps[second[z2], f0])]
                for idx in range(1, count):
                    c = step_cost[idx]
                    p1 = np.int64(q1[idx - 1])
                    c1 = np.int64(q1[idx])
                    if p1 != c1:
                        a1, b1 = first[p1], second[p1]
                        a2, b2 = first[c1], second[c1]
                        if a1 == a2 or a1 == b2 or b1 == a2 or b1 == b2:
                            s_q1 -= c
                        else:
                            s_q1 -= 2.0 * c
                    p2 = np.int64(q2[idx - 1])
                    c2 = np.int64(q2[idx])
                    if p2 != c2:
                        a1, b1 = first[p2], second[p2]
                        a2, b2 = first[c2], second[c2]
                        if a1 == a2 or a1 == b2 or b1 == a2 or b1 == b2:
                            s_q2 -= c
                        else:
                            s_q2 -= 2.0 * c
                    f = np.int64(active[idx])
                    _site_terms(evidence[s, f], e)
                    s_q1 += e[pair_code7(haps[first[c1], f], haps[second[c1], f])]
                    s_q2 += e[pair_code7(haps[first[c2], f], haps[second[c2], f])]
                s_opt = fwd_end_max if fwd_end_max >= end_max else end_max
                tol_q = _PAINT_TIE_TOL * (1.0 + abs(s_opt)) if np.isfinite(s_opt) else 0.0
                q1_ok = s_q1 >= s_opt - tol_q
                q2_ok = s_q2 >= s_opt - tol_q
                if q1_ok and q2_ok:
                    if _lex_cmp_path(q2, False, q1, False) < 0:
                        for idx in range(count):
                            path_fwd[idx] = q2[idx]
                    else:
                        for idx in range(count):
                            path_fwd[idx] = q1[idx]
                elif q1_ok:
                    for idx in range(count):
                        path_fwd[idx] = q1[idx]
                elif q2_ok:
                    for idx in range(count):
                        path_fwd[idx] = q2[idx]
                elif _prefer_second_path(path_fwd, path_bwd):
                    for idx in range(count):
                        path_fwd[idx] = path_bwd[idx]
            elif _prefer_second_path(path_fwd, path_bwd):
                for idx in range(count):
                    path_fwd[idx] = path_bwd[idx]

        # Fill states symmetrically across leading, interior uninformative, and trailing gaps.
        first_f = active[0]
        last_f = active[count - 1]
        for f in range(first_f + 1):
            states[s, f] = path_fwd[0]
        for idx in range(count - 1):
            f1 = active[idx]
            f2 = active[idx + 1]
            st1 = path_fwd[idx]
            st2 = path_fwd[idx + 1]
            states[s, f1] = st1
            for f in range(f1 + 1, f2):
                dl = f - f1
                dr = f2 - f
                if dl < dr:
                    states[s, f] = st1
                elif dr < dl:
                    states[s, f] = st2
                else:
                    states[s, f] = st1 if st1 <= st2 else st2
        for f in range(last_f, sites):
            states[s, f] = path_fwd[count - 1]
    return states


def paint(haps, evidence, kept, hazards):
    """int16 (S, L): the unordered founder-pair state (objective.unordered_pairs order) of every sample's maximum
    path under the refinement objective, canonicalising founder row order by mirror-invariant content key before
    running ``_paint_viterbi`` and unmapping states back to the caller's founder row indices."""
    haps_ro = frozen(haps, np.int16)
    evidence_ro = frozen(evidence, np.float32)
    kept_ro = frozen(kept, np.bool_)
    hazards_ro = frozen(hazards, np.float64)
    founders = haps_ro.shape[0]
    if founders <= 1 or haps_ro.shape[1] == 0:
        return _paint_viterbi(haps_ro, evidence_ro, kept_ro, hazards_ro)
    order = _mirror_row_order(haps_ro)
    if np.array_equal(order, np.arange(founders, dtype=np.int64)):
        return _paint_viterbi(haps_ro, evidence_ro, kept_ro, hazards_ro)
    canon_haps = frozen(haps_ro[order], np.int16)
    canon_states = _paint_viterbi(canon_haps, evidence_ro, kept_ro, hazards_ro)
    first_c, second_c = pair_tables(founders)
    oa = order[first_c]
    ob = order[second_c]
    lo = np.minimum(oa, ob)
    hi = np.maximum(oa, ob)
    state_map = (lo * founders - lo * (lo - 1) // 2 + (hi - lo)).astype(np.int16)
    return np.where(canon_states >= 0, state_map[np.maximum(canon_states, 0)], np.int16(-1)).astype(np.int16)


paint.kernel_declaration = _paint_viterbi.kernel_declaration  # type: ignore[attr-defined]
paint.overloads = _paint_viterbi.overloads  # type: ignore[attr-defined]


@kernel(overloads="f64[1], f64[1], i64[2], i64[1]*3, f64[1], f64[1], i64[2]", cache=True, nogil=True)
def _price_cut_inplace(forward, backward, index, pa, pb, trials, gains, joint, top):
    """Evaluate max(T + B after swapping rows) minus max(T + B) in O(K^2 + K * len(trials)) using caller scratch.

    Guards ``y < 0`` on unfilled top-3 slots so ``-inf`` rows never index ``index[x, -1]`` (A14-B06, A14-P04).
    """
    founders = len(index)
    for q in range(len(forward)):
        joint[q] = forward[q] + backward[q]
    base = -np.inf
    best_a, best_b = -1, -1
    for x in range(founders):
        m0, m1, m2 = -np.inf, -np.inf, -np.inf
        y0, y1, y2 = -1, -1, -1
        for y in range(founders):
            value = joint[index[x, y]]
            if value > m0:
                m0, m1, m2 = value, m0, m1
                y0, y1, y2 = y, y0, y1
            elif value > m1:
                m1, m2 = value, m1
                y1, y2 = y, y1
            elif value > m2:
                m2, y2 = value, y
        top[x, 0], top[x, 1], top[x, 2] = y0, y1, y2
        if m0 > base:
            base, best_a, best_b = m0, x, y0

    for i in range(len(trials)):
        a, b = pa[trials[i]], pb[trials[i]]
        if best_a != a and best_a != b and best_b != a and best_b != b:
            best = base
        else:
            best = joint[index[a, b]]
            for x in range(founders):
                if x == a or x == b:
                    continue
                for rank in range(3):
                    y = top[x, rank]
                    if y < 0:
                        break
                    if y != a and y != b:
                        best = max(best, joint[index[x, y]])
                        break
        aa, bb = index[a, a], index[b, b]
        best = max(best, forward[aa] + backward[bb], forward[bb] + backward[aa])
        for x in range(founders):
            if x != a and x != b:
                ax, bx = index[a, x], index[b, x]
                best = max(best, forward[ax] + backward[bx], forward[bx] + backward[ax])
        gains[i] = best - base
    return base


@kernel(overloads="f64[1], f64[1], i64[2], i64[1]*3, f64[1]", cache=True, nogil=True)
def _price_cut(forward, backward, index, pa, pb, trials, gains):
    """Evaluate max(T + B after swapping rows) minus max(T + B), in O(K^2 + K * len(trials))."""
    joint = np.empty(len(forward), np.float64)
    top = np.empty((len(index), 3), np.int64)
    _price_cut_inplace(forward, backward, index, pa, pb, trials, gains, joint, top)


@kernel(
    overloads="i8[2], f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1]*3, i64[2], i64[1], i64[1], f64[1]*3, i64, i64",
    parallel=True, nogil=True, cache=True,
)
def _price_sample_batch(dosages, evidence, kept, hazards, cuts, offsets, trials, index, pa, pb,
                        total, strongest, sample_base, start, stop):
    """One backward and one forward pass per sample. Each cut uses its first informative site to the right."""
    sites, states = dosages.shape
    founders = len(index)
    per_sample = np.zeros((stop - start, len(trials)))
    for s in prange(stop - start):
        sample = start + np.int64(s)
        active = np.empty(sites, np.int64)
        cost = np.empty(sites)
        count = 0
        mass = 0.0
        for site in range(sites):
            mass += hazards[site]
            if informative_at(evidence, kept, sample, site):
                active[count] = site
                cost[count] = gap_cost(mass, float(founders)) if count else np.inf
                count += 1
                mass = 0.0
        if count < 2:
            continue
        lo = np.searchsorted(cuts, active[0], side="right")
        hi = np.searchsorted(cuts, active[count - 1], side="right")
        if lo == hi:
            continue

        backward = np.empty((hi - lo, states))
        row = np.zeros(states)
        maxima = np.empty(founders)
        terms = np.empty(7)
        joint = np.empty(states, np.float64)
        top = np.empty((founders, 3), np.int64)
        cut = hi - 1
        for i in range(count - 1, 0, -1):
            site = active[i]
            _site_terms(evidence[sample, site], terms)
            for q in range(states):
                row[q] += terms[dosages[site, q]]
            while cut >= lo and cuts[cut] > active[i - 1]:
                backward[cut - lo, :] = row
                cut -= 1
            if cut < lo:
                break
            transition(row, cost[i], maxima)

        row[:] = 0.0
        cut = lo
        for i in range(count):
            site = active[i]
            transition(row, cost[i], maxima)
            while cut < hi and cuts[cut] <= site:
                left, right = offsets[cut], offsets[cut + 1]
                base_val = _price_cut_inplace(
                    row, backward[cut - lo], index, pa, pb, trials[left:right], per_sample[s, left:right], joint, top
                )
                if cut == lo and np.isfinite(base_val):
                    sample_base[sample] = base_val
                cut += 1
            if cut == hi:
                break
            _site_terms(evidence[sample, site], terms)
            for q in range(states):
                row[q] += terms[dosages[site, q]]

    # Each cell is independent. Accumulate batches and samples within each batch in sample order.
    for cut in prange(len(cuts)):
        for s in range(stop - start):
            for trial in range(offsets[cut], offsets[cut + 1]):
                gain = per_sample[s, trial]
                total[trial] += gain
                strongest[trial] = max(strongest[trial], gain)


def offers_site_exchange(founders: int, objective_sites: int) -> bool:
    """Whether a component has at least two founders and at least one interior objective-site cut."""
    return int(founders) >= 2 and int(objective_sites) >= 2


def site_exchange_coarse_grid(
    kept: np.ndarray,
    hazards: np.ndarray,
    *,
    max_coarse_morgans: float = SITE_EXCHANGE_MAX_COARSE_MORGANS,
    max_coarse_sites: int = SITE_EXCHANGE_MAX_COARSE_SITES,
    reset_rate: float = DEFAULT_RESET_RATE,
) -> np.ndarray:
    """Symmetric Morgan-capped coarse cut indices in objective-site coordinates {1, ..., M - 1} (H10).

    Marches symmetrically inward from both ends of the objective sites so that every gap between
    consecutive coarse cuts (and at both tails) spans at most ``max_coarse_morgans`` (0.025 cM)
    AND at most ``max_coarse_sites`` (25) objective sites, falling back to single-site resolution
    wherever adjacent objective sites are spaced further apart than ``max_coarse_morgans``.
    Depends only on ``kept`` and ``hazards`` (100% 0/1 REF/ALT invariant and exact chromosome-mirror
    symmetric: ``c in grid <==> (M - c) in grid_reversed``).
    """
    objective = np.flatnonzero(np.asarray(kept, dtype=np.bool_))
    m_sites = len(objective)
    if m_sites < 2:
        return np.empty(0, dtype=np.int64)
    max_sites = max(1, int(max_coarse_sites))
    max_morgans = float(max_coarse_morgans)
    rate = float(reset_rate)
    haz = np.asarray(hazards, dtype=np.float64)
    sub = haz[int(objective[0]) + 1 : int(objective[-1]) + 1]
    rel_starts = objective[:-1] - objective[0]
    edge_hazard = np.add.reduceat(sub, rel_starts)
    edge_m = np.maximum(0.0, edge_hazard / rate) if rate > 0.0 else np.zeros(m_sites - 1, dtype=np.float64)

    # Local Morgan step between adjacent cut midpoints: step_m[c] is the distance from cut c - 1 to cut c
    # (with cut 0 at objective[0] and cut M at objective[M - 1]). Exact reversal of edge_m reverses step_m[1:].
    step_m = np.zeros(m_sites + 1, dtype=np.float64)
    step_m[1] = 0.5 * edge_m[0]
    if m_sites > 2:
        step_m[2:m_sites] = 0.5 * (edge_m[:-1] + edge_m[1:])
    step_m[m_sites] = 0.5 * edge_m[-1]
    steps = step_m.tolist()
    tol_m = max_morgans * (1.0 + _COARSE_SNAP_REL)

    left = 0
    right = m_sites
    left_cuts: list[int] = []
    right_cuts: list[int] = []
    while right - left > 1:
        if right - left <= max_sites and sum(steps[left + 1 : right + 1]) <= tol_m:
            break
        hi_r = min(right - 1, left + max_sites)
        acc = steps[left + 1]
        next_left = left + 1
        for v in range(left + 2, hi_r + 1):
            nxt = acc + steps[v]
            if nxt > tol_m:
                break
            acc = nxt
            next_left = v

        lo_l = max(left + 1, right - max_sites)
        acc = steps[right]
        next_right = right - 1
        for w in range(right - 2, lo_l - 1, -1):
            nxt = acc + steps[w + 1]
            if nxt > tol_m:
                break
            acc = nxt
            next_right = w

        if next_left < next_right:
            left_cuts.append(next_left)
            right_cuts.append(next_right)
            left, right = next_left, next_right
        elif next_left == next_right:
            left_cuts.append(next_left)
            break
        else:
            # Every cut in [next_right, next_left] satisfies both caps on both sides; keep the exact center cut(s).
            mid = (next_right + next_left) // 2
            left_cuts.append(mid)
            if (next_right + next_left) % 2 == 1:
                left_cuts.append(mid + 1)
            break

    if not left_cuts and not right_cuts:
        mid = m_sites // 2
        left_cuts.append(mid)
        if m_sites % 2 == 1 and mid + 1 < m_sites:
            left_cuts.append(mid + 1)
    return np.asarray([*left_cuts, *reversed(right_cuts)], dtype=np.int64)


def _pricing_chunk_cuts(founders: int, samples: int) -> int:
    """Max cuts in a pricing chunk. At K=30, L=330,000 and 76 active threads, unchunked
    backward messages could reach 86.9 GiB. At most 3,797 cuts now use at most 1 GiB in total.

    Allow 128 bytes per possible (cut, pair) for refinement requests, scores and temporary
    arrays, including the per-cut counts and offsets. This also bounds one sample's gain row.
    """
    workers = max(1, min(samples, get_num_threads()))
    states = founders * (founders + 1) // 2
    pairs = founders * (founders - 1) // 2
    return max(1, _SITE_PRICE_CHUNK_BYTES // max(8 * states * workers, 128 * pairs))


def _pricing_dosages(haps):
    first, second = unordered_pairs(len(haps))
    return pair_dosages(frozen(haps, np.int16), first, second, 0, haps.shape[1])


def _price_requests(dosages, founders, evidence, kept, hazards, cuts, offsets, trials, *, sample_base=None):
    """Score a bounded chunk of requests in cut order, with lexicographic pair indices per cut."""
    total = np.zeros(len(trials))
    if not len(trials) or not len(evidence):
        return total, total.copy()
    strongest = np.full(len(trials), -np.inf)
    base_buf = np.zeros(len(evidence), np.float64) if sample_base is None else sample_base
    evidence, kept, hazards = frozen(evidence, np.float32), frozen(kept, np.bool_), frozen(hazards, np.float64)
    index = pair_index(founders)
    pa, pb = exchange_pairs(founders)
    batch = max(1, _SITE_GAIN_BATCH_BYTES // (8 * len(trials)))
    for start in range(0, len(evidence), batch):
        _price_sample_batch(
            dosages, evidence, kept, hazards, cuts, offsets, trials, index, pa, pb, total, strongest, base_buf,
            start, min(start + batch, len(evidence)),
        )
    return total, strongest


def site_exchange_prices(
    haps,
    evidence,
    kept,
    hazards,
    stride=None,
    *,
    cuts=None,
    reset_rate: float = DEFAULT_RESET_RATE,
    base_out: list[float] | None = None,
):
    """Cohort and strongest-sample max-path gains for the lexicographic row pairs at coarse cuts.

    When ``cuts`` (1D objective-site indices in {1, ..., M - 1}) is given, prices ``objective[cuts]``
    and returns arrays of shape ``(len(cuts), pairs)``. When ``stride`` is given (``cuts is None``),
    prices ``objective[::stride]`` with row 0 unused (zeros), preserving uniform-stride callers.
    When both are None, prices ``site_exchange_coarse_grid(kept, hazards, reset_rate=reset_rate)``.

    The inputs have the same meaning as in paint. With Q chunks, work per sample is
    O(Q L K^2 + G K^3). Each chunk takes one backward and one forward pass per sample,
    with the same recurrence at every cut. Chunking and gain batches preserve sample addition order.
    At K=30, L=330,000 and 76 threads an unchunked refinement call could use 86.9 GiB of backward
    messages. The joint limit is now 1 GiB (see _pricing_chunk_cuts).
    """
    founders = len(haps)
    pairs = founders * (founders - 1) // 2
    objective = np.flatnonzero(kept)
    sample_base = np.zeros(len(evidence), np.float64) if base_out is not None else None
    if cuts is None and stride is not None:
        grid = objective[:: int(stride)]
        result = np.zeros((len(grid), pairs))
        top = np.zeros_like(result)
        if len(grid) <= 1 or not pairs:
            if base_out is not None:
                base_out.append(0.0)
            return result, top
        dosages = _pricing_dosages(haps)
        chunk = _pricing_chunk_cuts(founders, len(evidence))
        pair_numbers = np.arange(pairs, dtype=np.int64)
        for lo in range(1, len(grid), chunk):
            hi = min(lo + chunk, len(grid))
            total, strongest = _price_requests(
                dosages, founders, evidence, kept, hazards, np.ascontiguousarray(grid[lo:hi]),
                np.arange(hi - lo + 1, dtype=np.int64) * pairs, np.tile(pair_numbers, hi - lo),
                sample_base=sample_base,
            )
            result[lo:hi] = total.reshape(hi - lo, pairs)
            top[lo:hi] = strongest.reshape(hi - lo, pairs)
        if base_out is not None and sample_base is not None:
            base_out.append(float(sample_base.sum()))
        return result, top

    grid_obj = (
        site_exchange_coarse_grid(kept, hazards, reset_rate=reset_rate)
        if cuts is None
        else np.asarray(cuts, dtype=np.int64)
    )
    result = np.zeros((len(grid_obj), pairs))
    top = np.zeros_like(result)
    if not len(grid_obj) or not pairs:
        if base_out is not None:
            base_out.append(0.0)
        return result, top
    physical = np.ascontiguousarray(objective[grid_obj], dtype=np.int64)
    dosages = _pricing_dosages(haps)
    chunk = _pricing_chunk_cuts(founders, len(evidence))
    pair_numbers = np.arange(pairs, dtype=np.int64)
    for lo in range(0, len(physical), chunk):
        hi = min(lo + chunk, len(physical))
        total, strongest = _price_requests(
            dosages, founders, evidence, kept, hazards, physical[lo:hi],
            np.arange(hi - lo + 1, dtype=np.int64) * pairs, np.tile(pair_numbers, hi - lo),
            sample_base=sample_base,
        )
        result[lo:hi] = total.reshape(hi - lo, pairs)
        top[lo:hi] = strongest.reshape(hi - lo, pairs)
    if base_out is not None and sample_base is not None:
        base_out.append(float(sample_base.sum()))
    return result, top


@kernel(overloads="i16[2]:ro, i64, i64", parallel=True, nogil=True, cache=True)
def locked_partners(states, founders, chunks):
    """int16 (K, L): the founder u that row v is locked to at each site (every sample using v is in {u, v},
    u != v); -1 where v is unused, used with several partners, or used twice by one sample.

    states: paint's result; chunks: the number of site ranges worked in parallel (sites are independent, so the
    result does not depend on it)."""
    samples, sites = states.shape
    first, second = unordered_pairs(founders)
    partner = np.full((founders, sites), -1, np.int16)
    for chunk in prange(chunks):
        users = np.zeros(founders, np.int64)
        for f in range(sites * chunk // chunks, sites * (chunk + 1) // chunks):
            for v in range(founders):
                users[v] = 0
            for s in range(samples):
                z = states[s, f]
                if z < 0:
                    continue
                a, b = first[z], second[z]
                users[a] += 1
                if users[a] == 1:
                    partner[a, f] = b
                elif partner[a, f] != b:
                    partner[a, f] = -2
                if a != b:
                    users[b] += 1
                    if users[b] == 1:
                        partner[b, f] = a
                    elif partner[b, f] != a:
                        partner[b, f] = -2
            for v in range(founders):
                if partner[v, f] == v or partner[v, f] == -2:
                    partner[v, f] = -1
    return partner


def pair_tables(founders: int) -> tuple[np.ndarray, np.ndarray]:
    """first[q], second[q] of the unordered pairs, in the objective's order."""
    upper = np.triu_indices(int(founders))
    return upper[0].astype(np.int64), upper[1].astype(np.int64)


def _run_anchors(states: np.ndarray, v: int, inside: int, outside: int, first, second) -> set[int]:
    """Founders that a sample using v at site ``inside`` pairs with v at site ``outside`` (an empty set off the
    component)."""
    if outside < 0 or outside >= states.shape[1]:
        return set()
    at_end = states[:, inside]
    users = (at_end >= 0) & ((first[at_end] == v) | (second[at_end] == v))
    beyond = states[users, outside]
    beyond = beyond[beyond >= 0]
    a, b = first[beyond], second[beyond]
    return set(np.where(a == v, b, a)[(a == v) | (b == v)].tolist())


def _extended_bounds(
    states: np.ndarray, v: int, u: int, carriers: np.ndarray, left: int, right: int, first, second
) -> tuple[int, int]:
    """[start, stop): the maximal site interval containing the strict run [left, right) on which some carrier uses v
    and every carrier that uses v is in the state {u, v}. Only the carriers' states are read. Each side is scanned
    outward in windows that double from the run's length; the result does not depend on the windows."""
    sites = states.shape[1]

    def holds(lo: int, hi: int) -> np.ndarray:
        block = states[carriers, lo:hi]
        using = (block >= 0) & ((first[block] == v) | (second[block] == v))
        partner = np.where(first[block] == v, second[block], first[block])
        return using.any(axis=0) & ~(using & (partner != u)).any(axis=0)

    stop, site, width = sites, right, max(1, right - left)
    while site < sites:
        hi = min(sites, site + width)
        failed = np.flatnonzero(~holds(site, hi))
        if len(failed):
            stop = site + int(failed[0])
            break
        site, width = hi, 2 * width
    start, site, width = 0, left, max(1, right - left)
    while site > 0:
        lo = max(0, site - width)
        failed = np.flatnonzero(~holds(lo, site))
        if len(failed):
            start = lo + int(failed[-1]) + 1
            break
        site, width = lo, 2 * width
    return start, stop


def candidates(states: np.ndarray, partner: np.ndarray) -> list[dict[str, Any]]:
    """Locked runs with an anchor, strict and extended: dicts v, u, w, start, stop (component sites, half-open),
    carriers (sample rows), extended (bool).

    states: paint's int16 (S, L); partner: locked_partners' int16 (K, L). A strict run is a maximal run of sites
    where partner[v] = u >= 0; its carriers are every sample whose path uses v at some site of it. Its extended run
    is the maximal interval containing it on which some carrier uses v and every carrier using v is in the state
    {u, v} (samples outside the carriers are not read); it is offered, with the same carriers, when it is longer
    than the strict run. One candidate per distinct anchor w: a founder (not u, not v) that a sample using v at an
    end of the run pairs with v at the neighbouring site outside it; an extended run also keeps its strict run's
    anchors. A candidate equal to an earlier one on (v, u, w, start, stop) is dropped. Painted states only, no
    allele. Order: v, start, stop, w ascending."""
    founders, sites = partner.shape
    first, second = pair_tables(founders)
    found = []
    offered: set[tuple[int, int, int, int, int]] = set()
    for v in range(founders):
        row = partner[v]
        bounds = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, sites]
        for left, right in zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
            u = int(row[left])
            if u < 0:
                continue
            block = states[:, left:right]
            uses = ((block >= 0) & ((first[block] == v) | (second[block] == v))).any(axis=1)
            carriers = [int(s) for s in np.flatnonzero(uses)]
            anchors = _run_anchors(states, v, left, left - 1, first, second)
            anchors |= _run_anchors(states, v, right - 1, right, first, second)
            for w in sorted(anchors - {u, v}):
                offered.add((v, u, int(w), int(left), int(right)))
                found.append(dict(v=v, u=u, w=int(w), start=int(left), stop=int(right), carriers=carriers,
                                  extended=False))
            start, stop = _extended_bounds(states, v, u, np.asarray(carriers, np.intp), left, right, first, second)
            if (start, stop) == (left, right):
                continue
            anchors |= _run_anchors(states, v, start, start - 1, first, second)
            anchors |= _run_anchors(states, v, stop - 1, stop, first, second)
            for w in sorted(anchors - {u, v}):
                key = (v, u, int(w), int(start), int(stop))
                if key in offered:
                    continue
                offered.add(key)
                found.append(dict(v=v, u=u, w=int(w), start=int(start), stop=int(stop), carriers=carriers,
                                  extended=True))
    found.sort(key=lambda candidate: (candidate["v"], candidate["start"], candidate["stop"], candidate["w"]))
    return found


def exchange_row(v: np.ndarray, u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """int8: X = v where u = v, else 1 - w; uncalled (-1) where a needed call is missing (v and u always, w where
    u != v). Arguments are alleles 0/1, any negative value meaning uncalled."""
    v, u, w = np.asarray(v), np.asarray(u), np.asarray(w)
    result = np.full(v.shape, -1, np.int8)
    same = (u >= 0) & (v >= 0) & (u == v)
    result[same] = v[same]
    different = (u >= 0) & (v >= 0) & (u != v) & (w >= 0)
    result[different] = 1 - w[different]
    return result


def is_copy(x: np.ndarray, haps: np.ndarray, sites: np.ndarray) -> bool:
    """The copy predicate: True when SOME founder row has no called disagreement with x on the run.

    x: int (l) the exchange row on the run; haps: int (K, l) the founder rows' alleles there (negative = uncalled),
    row v included; sites: bool (l) the run's objective sites. An uncalled allele on either side agrees with
    anything, so missing calls never make x new, and a row that only erases calls of v is a copy of v."""
    x, haps = np.asarray(x), np.asarray(haps)
    both = np.asarray(sites, np.bool_)[None, :] & (haps >= 0) & (x[None, :] >= 0)
    return bool(np.any(~np.any(both & (haps != x[None, :]), axis=1)))


def with_exchange_row(
    panel: PreparedPanel, source: int, start: int, stop: int, alleles: np.ndarray, released: np.ndarray
) -> PreparedPanel:
    """The prepared panel with one exchange row appended.

    The new row is the block's row ``source`` on every field, except on the block-local sites [start, stop) of the
    run. There its inference is ``alleles``, the exchange row built from what assembly reads of the three rows, and
    its released calls are ``released``, the same rule applied to the three rows' released calls (both int8, -1
    uncalled): an allele that local selection withheld from one of the rows is withheld from the exchange row too,
    whatever assembly read there, so the stages after assembly and the published panel hold released alleles only.
    The ALT probability is the read allele (0.5 where uncalled) and no supporter is recorded. Inside the run a call
    at a site outside the objective that belonged to the source row's content is not carried over."""
    alleles, released = np.asarray(alleles, np.int8), np.asarray(released, np.int8)
    if (
        alleles.shape != (stop - start,) or released.shape != alleles.shape
        or not 0 <= start < stop <= panel.sites or not 0 <= source < panel.rows
    ):
        raise ValueError("exchange row needs a source row and the read and released alleles of its site range")
    if panel.rows + 1 > LEAF_ROW_CAPACITY:
        raise InvariantError("a block cannot hold more prepared rows than the int16 code of uncalled alleles")

    def extended(name: str, inside: np.ndarray) -> np.ndarray:
        field = np.asarray(getattr(panel, name))
        row = field[source].copy()
        row[start:stop] = inside
        return np.vstack([field, row[None, :]])

    return replace(
        panel,
        released=extended("released", released),
        inference=extended("inference", alleles),
        alt_probability=extended("alt_probability", np.where(alleles >= 0, alleles, 0.5).astype(np.float64)),
        support=extended("support", np.zeros(stop - start)),
    )


def extended_identity(
    identity: np.ndarray | None, rows: int, sites: int, source: int, start: int, stop: int
) -> np.ndarray:
    """int16 (rows + 1, sites): a block's latent identities with one exchange row appended.

    identity[r, t] is the row whose unknown allele an uncalled cell (r, t) shares (None: every row its own). The
    appended row shares the source row's outside [start, stop) and has its own inside."""
    if identity is None:
        identity = np.repeat(np.arange(rows, dtype=np.int16)[:, None], sites, axis=1)
    row = np.asarray(identity)[source].copy()
    row[start:stop] = rows
    return np.vstack([identity, row[None, :]])


def with_splice_row(panel: PreparedPanel, source: int, donor: int, start: int, stop: int) -> PreparedPanel:
    """Append a prepared row copying donor on [start, stop) and source elsewhere in every published field."""
    if not 0 <= start < stop <= panel.sites or not (0 <= source < panel.rows and 0 <= donor < panel.rows):
        raise ValueError("splice row needs source and donor rows and a block-local site range")
    if panel.rows + 1 > LEAF_ROW_CAPACITY:
        raise InvariantError("a block cannot hold more prepared rows than the int16 code of uncalled alleles")

    def extended(field: np.ndarray) -> np.ndarray:
        row = field[source].copy()
        row[start:stop] = field[donor, start:stop]
        return np.vstack([field, row[None, :]])

    return replace(
        panel,
        released=extended(panel.released),
        inference=extended(panel.inference),
        alt_probability=extended(panel.alt_probability),
        support=extended(panel.support),
    )


def spliced_identity(
    identity: np.ndarray | None, rows: int, sites: int, source: int, donor: int, start: int, stop: int
) -> np.ndarray:
    """Append the latent owner IDs from donor on [start, stop) and source elsewhere."""
    if identity is None:
        identity = np.repeat(np.arange(rows, dtype=np.int16)[:, None], sites, axis=1)
    row = identity[source].copy()
    row[start:stop] = identity[donor, start:stop]
    return np.vstack([identity, row[None, :]])


def coded_alleles(
    panels: Sequence[PreparedPanel], rows: np.ndarray, latent: Sequence[np.ndarray | None]
) -> np.ndarray:
    """int16 (K, L), read-only: the founder paths' coded alleles (coded_leaf of every block, gathered)."""
    parts = [coded_leaf(panel, latent[block])[rows[:, block]] for block, panel in enumerate(panels)]
    return frozen(np.concatenate(parts, axis=1), np.int16)


def released_alleles(panels: Sequence[PreparedPanel], rows: np.ndarray) -> np.ndarray:
    """int8 (K, L), read-only: the founder paths' released calls at kept sites (-1 where local selection withheld the
    allele and at every not-kept site): what the stages after assembly read of these rows."""
    parts = []
    for block, panel in enumerate(panels):
        part = np.array(np.asarray(panel.released)[rows[:, block]], dtype=np.int8)
        part[:, ~np.asarray(panel.kept, np.bool_)] = -1
        parts.append(part)
    return frozen(np.concatenate(parts, axis=1), np.int8)


def _entries(
    candidate: dict[str, Any], x: np.ndarray, released: np.ndarray, rows: np.ndarray, offsets: np.ndarray
) -> list[tuple]:
    """[(block, source row, block-local start, stop, alleles, released alleles)] of one candidate's exchange row."""
    v, left, right = candidate["v"], candidate["start"], candidate["stop"]
    first_block = int(np.searchsorted(offsets, left, side="right") - 1)
    last_block = int(np.searchsorted(offsets, right - 1, side="right") - 1)
    entries = []
    for block in range(first_block, last_block + 1):
        lo, hi = int(offsets[block]), int(offsets[block + 1])
        start, stop = max(left, lo), min(right, hi)
        entries.append((
            block, int(rows[v, block]), start - lo, stop - lo,
            x[start - left : stop - left], released[start - left : stop - left],
        ))
    return entries


def _batches(trials: list[tuple], panels: Sequence[PreparedPanel], capacity: int) -> list[list[tuple]]:
    """The round's candidates in consecutive batches whose appended rows fit ``capacity`` rows in every block."""
    batches: list[list[tuple]] = []
    current: list[tuple] = []
    load: dict[int, int] = {}
    for trial in trials:
        blocks = [entry[0] for entry in trial[1]]
        if any(panels[block].rows + 1 > capacity for block in blocks):
            raise InvariantError("a block cannot hold more prepared rows than the int16 code of uncalled alleles")
        if current and any(panels[block].rows + load.get(block, 0) + 1 > capacity for block in blocks):
            batches.append(current)
            current, load = [], {}
        current.append(trial)
        for block in blocks:
            load[block] = load.get(block, 0) + 1
    if current:
        batches.append(current)
    return batches


def shared_exchange_support(
    delta: np.ndarray, carriers: Sequence[int], founders: int, sites: int
) -> tuple[float, float, float]:
    """Carrier-backed gain, gain after the strongest carrier is removed, and the conditional edit cost in nats.

    Retain every cohort loss. Only old carriers supply positive evidence about the locked row.
    On the old paint a boundary, its inside direction, v and the rank of w given v,u identify a trial up to the
    choice between a strict run and its extension, which the cost does not count (at most log 2 nats more).
    """
    carrier_gain = delta[np.asarray(carriers, np.intp)]
    supported = float(np.minimum(delta, 0.0).sum() + np.maximum(carrier_gain, 0.0).sum())
    residual = supported - max(0.0, float(carrier_gain.max()))
    if sites < 2 or founders < 3:
        return supported, residual, math.inf
    description = math.log(2 * (sites - 1) * founders * (founders - 2))
    return supported, residual, description


def exchange_pass(
    rows: np.ndarray,
    panels: Sequence[PreparedPanel],
    latent: Sequence[np.ndarray | None],
    evidence: np.ndarray,
    kept: np.ndarray,
    hazards: np.ndarray,
    build: Callable[[Sequence[PreparedPanel], Sequence[np.ndarray | None]], Any],
    team: Any,
    *,
    row_capacity: int = LEAF_ROW_CAPACITY,
) -> tuple[np.ndarray, list[PreparedPanel], list[np.ndarray | None], list[tuple], dict[str, Any]]:
    """Commit exchange rows one at a time until no candidate passes.

    rows: int64 (K, B) the founder paths; panels: the component's prepared panels (earlier exchange rows included);
    latent: their latent identities (None for a block without exchange rows); evidence: float32 (S, L, 3) the
    centred scoring view; kept: bool (L) the objective's sites (ComponentWorkspace.kept; exchange rows never change
    it); hazards: float64 (L); build(panels, latent) -> the refinement engine that scores a panel exactly;
    team: the caller's thread team (engine.per_sample's budget; team.threads() chunks the locked-run scan).

    Returns (rows, panels, latent, entries, report). entries: the appended rows in commitment order
    [(block, source row, start, stop, -1, alleles, released alleles)] (alleles: the row as assembly reads it;
    released alleles: the same rule on the three rows' released calls, with_exchange_row). report: rounds (candidates, copies, scored, passing, F of the
    round's panel), accepted (v, u, w, sites, carriers, extended, per-sample gains, F before and after),
    F_committed (the expected exact score of the returned panel; None without a commitment).
    """
    rows = np.ascontiguousarray(rows, np.int64).copy()
    panels, latent = list(panels), list(latent)
    founders = rows.shape[0]
    report: dict[str, Any] = dict(rounds=[], accepted=[], F_committed=None)
    entries_out: list[tuple] = []
    if founders < 3 or rows.shape[1] < 1 or sum(panel.sites for panel in panels) < 2:  # no third row or interior cut
        return rows, panels, latent, entries_out, report
    offsets = np.concatenate([[0], np.cumsum([panel.sites for panel in panels])]).astype(np.int64)
    positions = np.concatenate([np.asarray(panel.positions) for panel in panels])
    evidence, kept, hazards = frozen(evidence, np.float32), frozen(kept, np.bool_), frozen(hazards, np.float64)
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    committed: float | None = None
    while True:
        haps = coded_alleles(panels, rows, latent)
        calls = released_alleles(panels, rows)
        states = paint(haps, evidence, kept, hazards)
        partner = locked_partners(frozen(states, np.int16), founders, max(1, int(team.threads())))
        found = candidates(states, partner)
        record: dict[str, Any] = dict(candidates=len(found), copies=0, scored=0, passing=0, F=None)
        report["rounds"].append(record)
        trials = []
        for candidate in found:
            left, right = candidate["start"], candidate["stop"]
            sites = np.asarray(kept[left:right])
            run = np.where(haps[:, left:right] >= 0, haps[:, left:right], -1).astype(np.int8)
            v, u, w = (run[candidate[name]] for name in ("v", "u", "w"))
            x = np.where(sites, exchange_row(v, u, w), v).astype(np.int8)
            # the row's released calls: the same rule on the released calls of the three rows (not on the reading)
            v_released, u_released, w_released = (calls[candidate[name], left:right] for name in ("v", "u", "w"))
            x_released = np.where(sites, exchange_row(v_released, u_released, w_released), v_released).astype(np.int8)
            if is_copy(x, run, sites):
                record["copies"] += 1
                continue
            called = sites & (v >= 0) & (u >= 0) & (w >= 0)
            candidate.update(
                changed_sites=int((x != v).sum()),
                dose_off_sites=int((called & (v == u) & (w != v)).sum()),
                start_bp=int(positions[left]),
                stop_bp=int(positions[right - 1]),
            )
            trials.append((candidate, _entries(candidate, x, x_released, rows, offsets)))
        if not trials:
            break
        passing_trials = []
        for batch in _batches(trials, panels, row_capacity):
            trial_panels, trial_latent, paths = list(panels), list(latent), []
            for candidate, entries in batch:
                path = rows.copy()
                for block, source, start, stop, alleles, released in entries:
                    panel = trial_panels[block]
                    trial_latent[block] = extended_identity(
                        trial_latent[block], panel.rows, panel.sites, source, start, stop
                    )
                    trial_panels[block] = with_exchange_row(panel, source, start, stop, alleles, released)
                    path[candidate["v"], block] = panel.rows
                paths.append(path)
            engine = build(trial_panels, trial_latent)
            base = np.asarray(engine.per_sample(rows, team), np.float64)
            current = float(base.sum())
            if record["F"] is None:
                record["F"] = current
                if committed is not None:
                    # The committed panel on this round's engine: equal to its commitment up to summation order.
                    report["accepted"][-1]["F_recheck"] = current
                    if current < committed - floor:
                        raise InvariantError("an exchange commitment lowered the exact objective")
            for (candidate, entries), path in zip(batch, paths, strict=True):
                delta = np.asarray(engine.per_sample(path, team), np.float64) - base
                gain = float(delta.sum())
                without_top = float(delta.sum() - delta.max())
                candidate.update(gain=gain, gain_without_top=without_top, F_before=current, F_after=current + gain)
                record["scored"] += 1
                if gain > floor and without_top > floor:
                    backed, residual, description = shared_exchange_support(
                        delta, candidate["carriers"], founders, haps.shape[1]
                    )
                    if backed - description <= floor or residual <= floor:
                        continue
                    candidate.update(carrier_backed_gain=backed, carrier_residual=residual,
                                     edit_code_nats=description, component_sites=int(haps.shape[1]))
                    record["passing"] += 1
                    changes = [[int(s), float(delta[s])] for s in np.flatnonzero(delta != 0.0)]
                    passing_trials.append((gain, candidate, entries, changes))
        if not passing_trials:
            break
        gains = [float(item[0]) for item in passing_trials]
        f_scale = max(
            max(abs(float(item[1]["F_before"])), abs(float(item[1]["F_after"])))
            for item in passing_trials
        )
        tie_q = ties.quantum("refine_F", f_scale)
        cls_res = ties.tie_classes(gains, tie_q, descending=True)
        win_cls = int(cls_res.classes[cls_res.winner])
        if float(cls_res.spans[win_cls]) > ties.WIDE_CLASS_QUANTA * tie_q:
            top_gain = max(gains)
            top_class = [item for item in passing_trials if item[0] >= top_gain - tie_q]
        else:
            top_class = [passing_trials[int(i)] for i in cls_res.members(win_cls)]
        if len(top_class) == 1:
            _, candidate, entries, changes = top_class[0]
        else:
            kept_arr = np.asarray(kept, dtype=np.bool_)
            haps_all = np.where(haps >= 0, haps, -1).astype(np.int8)
            haps_kept = np.ascontiguousarray(haps_all[:, kept_arr])
            base_digests = [_row_mirror_digest(haps_kept[k]) for k in range(founders)]
            kept_prefix = np.concatenate([[0], np.cumsum(kept_arr, dtype=np.int64)])
            n_kept = int(kept_prefix[-1])
            total_sites = haps.shape[1]

            def _exchange_tie_key(item):
                _, cand, ent, _ = item
                v_idx = int(cand["v"])
                row_v = haps_all[v_idx].copy()
                left, right = int(cand["start"]), int(cand["stop"])
                row_v[left:right] = np.concatenate([np.asarray(e[4], dtype=np.int8) for e in ent])
                digests = list(base_digests)
                digests[v_idx] = _row_mirror_digest(row_v[kept_arr])
                kept_center_dist = abs((int(kept_prefix[left]) + int(kept_prefix[right])) - n_kept)
                site_center_dist = abs((left + right) - total_sites)
                return (_panel_mirror_digest(digests), kept_center_dist, site_center_dist, right - left)

            _, candidate, entries, changes = min(top_class, key=_exchange_tie_key)
        for block, source, start, stop, alleles, released in entries:
            panel = panels[block]
            latent[block] = extended_identity(latent[block], panel.rows, panel.sites, source, start, stop)
            panels[block] = with_exchange_row(panel, source, start, stop, alleles, released)
            rows[candidate["v"], block] = panel.rows
            entries_out.append(
                (block, source, start, stop, -1, np.asarray(alleles, np.int8), np.asarray(released, np.int8))
            )
        commit = getattr(build, "commit", None)
        if commit is not None:
            commit(panels, latent)
        committed = float(candidate["F_after"])
        report["accepted"].append(
            dict(candidate, sample_gains=changes, rows=len(entries), round=len(report["rounds"]) - 1)
        )
    report["F_committed"] = committed
    return rows, panels, latent, entries_out, report


def _refine_site_groups(
    haps,
    evidence,
    kept,
    hazards,
    objective,
    allowed,
    runs,
    centres,
    brackets_lo,
    brackets_hi,
    pair_numbers,
    *,
    is_block_start=None,
    f_before: float = 0.0,
):
    """Price the union of each group's exact coarse-grid bracket in bounded chunks and select each group's
    best cut symmetrically (preferring block-boundary cuts on flat plateaus, then plateau midpoint, center
    distance, and mirror-invariant pair content)."""
    founders = len(haps)
    pairs = founders * (founders - 1) // 2
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    chunk = _pricing_chunk_cuts(founders, len(evidence))
    dosages = _pricing_dosages(haps)
    group_cands: list[list[tuple[int, float, float]]] = [[] for _ in range(len(centres))]

    span_start = max(1, int(brackets_lo.min()))
    span_stop = min(len(objective), int(brackets_hi.max()) + 1)
    for lo in range(span_start, span_stop, chunk):
        hi = min(lo + chunk, span_stop)
        active = np.flatnonzero((brackets_lo < hi) & (brackets_hi >= lo))
        if not len(active):
            continue
        requested = np.zeros((hi - lo, pairs), dtype=bool)
        group_cuts = []
        for g in active:
            a = max(lo, int(brackets_lo[g]))
            b = min(hi, int(brackets_hi[g]) + 1)
            rel = np.arange(a, b, dtype=np.int64)
            inside = allowed[rel] & (runs[rel] == runs[centres[g]])
            valid = rel[inside]
            if len(valid):
                rel_idx = valid - lo
                p = int(pair_numbers[g])
                requested[rel_idx, p] = True
                group_cuts.append((int(g), rel_idx, p))
        counts = np.count_nonzero(requested, axis=1)
        cuts = objective[lo:hi][counts > 0]
        if not len(cuts):
            continue
        offsets = np.r_[0, np.cumsum(counts[counts > 0], dtype=np.int64)]
        total, strongest = _price_requests(
            dosages, founders, evidence, kept, hazards, cuts, offsets, np.flatnonzero(requested) % pairs,
        )
        deletion = total - strongest
        gain_grid = np.full(requested.shape, -np.inf)
        gain_grid[requested] = np.where((total > floor) & (deletion > floor), total, -np.inf)
        deletion_grid = np.empty(requested.shape)
        deletion_grid[requested] = deletion
        for g, rel_idx, p in group_cuts:
            gains = gain_grid[rel_idx, p]
            for pos in np.flatnonzero(gains > floor).tolist():
                r_i = int(rel_idx[pos])
                group_cands[g].append((r_i + lo, float(gains[pos]), float(deletion_grid[r_i, p])))

    pa, pb = exchange_pairs(founders)
    m_sites = len(objective)
    haps_kept = np.ascontiguousarray(np.where(haps[:, objective] >= 0, haps[:, objective], -1), dtype=np.int8)
    winners = []
    for g, cands in enumerate(group_cands):
        if not cands:
            continue
        pair = int(pair_numbers[g])
        a, b = int(pa[pair]), int(pb[pair])
        peak = max(item[1] for item in cands)
        tie_q = ties.quantum("refine_F", max(abs(f_before), abs(f_before + peak)))
        tied = [item for item in cands if item[1] >= peak - tie_q]
        if is_block_start is not None:
            boundary_tied = [item for item in tied if bool(is_block_start[item[0]])]
            pool = boundary_tied if boundary_tied else tied
        else:
            pool = tied
        if len(pool) == 1:
            cut_idx, val, del_val = pool[0]
        else:
            mid2 = min(item[0] for item in pool) + max(item[0] for item in pool)
            cut_idx, val, del_val = min(
                pool,
                key=lambda item: (
                    abs(2 * item[0] - mid2),
                    abs(2 * item[0] - m_sites),
                    _pair_swap_mirror_digest(haps_kept, a, b, item[0]),
                ),
            )
        is_bnd = bool(is_block_start[cut_idx]) if is_block_start is not None else False
        winners.append((a, b, int(objective[cut_idx]), float(val), float(del_val), is_bnd, int(cut_idx)))

    if not winners:
        return []
    win_gains = [item[3] for item in winners]
    short_scale = max(max(abs(f_before), abs(f_before + v)) for v in win_gains)
    short_q = ties.quantum("refine_F", short_scale)
    cls_res = ties.tie_classes(win_gains, short_q, descending=True)

    def _shortlist_key(idx: int):
        a, b, _, gain_v, _, is_bnd, cut_idx = winners[idx]
        c_id = int(cls_res.classes[idx])
        wide = float(cls_res.spans[c_id]) > ties.WIDE_CLASS_QUANTA * short_q
        return (
            c_id,
            -gain_v if wide else 0.0,
            0 if is_bnd else 1,
            abs(2 * cut_idx - m_sites),
            _pair_swap_mirror_digest(haps_kept, a, b, cut_idx),
        )

    ordered = sorted(range(len(winners)), key=_shortlist_key)[: SITE_EXCHANGE_SHORTLIST_PER_FOUNDER * founders]
    return [winners[idx][:5] for idx in ordered]


def _priced_site_candidates(
    haps,
    evidence,
    kept,
    hazards,
    family_allowed,
    capacity_allowed,
    *,
    reset_rate: float = DEFAULT_RESET_RATE,
    is_block_start=None,
    f_before: float | None = None,
):
    """Shortlist the best refined sites from eligible runs of passing Morgan-capped coarse cuts."""
    objective = np.flatnonzero(kept)
    m_sites = len(objective)
    coarse_obj = site_exchange_coarse_grid(kept, hazards, reset_rate=reset_rate)
    if not len(coarse_obj) or len(haps) < 2:
        return [], 0, 0
    base_out: list[float] | None = [] if f_before is None else None
    total, strongest = site_exchange_prices(
        haps, evidence, kept, hazards, cuts=coarse_obj, reset_rate=reset_rate, base_out=base_out
    )
    f_base = float(f_before) if f_before is not None else (base_out[0] if base_out else 0.0)
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    passing = (total > floor) & (total - strongest > floor)
    family_obj, capacity_obj = family_allowed[objective], capacity_allowed[objective]
    skipped_family = int(np.count_nonzero(passing[~family_obj[coarse_obj]]))
    skipped_capacity = int(np.count_nonzero(passing[~capacity_obj[coarse_obj]]))
    allowed = family_obj & capacity_obj
    passing &= allowed[coarse_obj, None]

    # Run IDs split even at ineligible sites between two passing grid cuts.
    runs = np.cumsum(~allowed)
    separated = np.diff(runs[coarse_obj]) != 0
    pairs = total.shape[1]
    n_coarse = len(coarse_obj)
    # Exact adjacent coarse-grid bracket [prev_coarse, next_coarse] (inclusive) for each coarse cut.
    bracket_lo = np.empty(n_coarse, dtype=np.int64)
    bracket_hi = np.empty(n_coarse, dtype=np.int64)
    bracket_lo[0] = 1
    if n_coarse > 1:
        bracket_lo[1:] = coarse_obj[:-1]
        bracket_hi[:-1] = coarse_obj[1:]
    bracket_hi[-1] = m_sites - 1

    groups_list = []
    for pair in range(pairs):
        good = passing[:, pair]
        starts = np.flatnonzero(good & np.r_[True, separated | ~good[:-1]])
        stops = np.flatnonzero(good & np.r_[separated | ~good[1:], True]) + 1
        for left, right in zip(starts, stops, strict=True):
            run_vals = total[left:right, pair]
            peak_val = float(np.max(run_vals))
            peak_tol = ties.quantum("refine_F", max(abs(f_base), abs(f_base + peak_val)))
            tied_peaks = np.flatnonzero(run_vals >= peak_val - peak_tol)
            first_peak = int(left + tied_peaks[0])
            last_peak = int(left + tied_peaks[-1])
            mid_peak = int(left + tied_peaks[len(tied_peaks) // 2])
            groups_list.append((
                int(coarse_obj[mid_peak]),
                int(bracket_lo[first_peak]),
                int(bracket_hi[last_peak]),
                pair,
            ))
    if not groups_list:
        return [], skipped_family, skipped_capacity

    groups_list.sort(key=lambda item: (item[0], item[3]))
    centres = np.asarray([g[0] for g in groups_list], dtype=np.int64)
    lo_bounds = np.asarray([g[1] for g in groups_list], dtype=np.int64)
    hi_bounds = np.asarray([g[2] for g in groups_list], dtype=np.int64)
    pair_numbers = np.asarray([g[3] for g in groups_list], dtype=np.int64)
    del groups_list, total, strongest, passing
    if is_block_start is None:
        block_start_obj = None
    else:
        block_of = np.cumsum(np.asarray(is_block_start, dtype=np.bool_), dtype=np.int64)
        obj_blocks = block_of[objective]
        block_start_obj = np.zeros(m_sites, dtype=np.bool_)
        if m_sites > 1:
            block_start_obj[1:] = obj_blocks[1:] != obj_blocks[:-1]
    offered = _refine_site_groups(
        haps,
        evidence,
        kept,
        hazards,
        objective,
        allowed,
        runs,
        centres,
        lo_bounds,
        hi_bounds,
        pair_numbers,
        is_block_start=block_start_obj,
        f_before=f_base,
    )
    return offered, skipped_family, skipped_capacity


def _site_trial(rows, panels, latent, a, b, block, site):
    """Exchange two founder paths after a block-local cut, appending two rows for an interior cut."""
    trial_rows, trial_panels, trial_latent = rows.copy(), list(panels), list(latent)
    entries = []
    if site:
        panel = panels[block]
        for founder, other in ((a, b), (b, a)):
            source, donor = int(rows[founder, block]), int(rows[other, block])
            current = trial_panels[block]
            trial_latent[block] = spliced_identity(
                trial_latent[block], current.rows, panel.sites, source, donor, site, panel.sites
            )
            trial_panels[block] = with_splice_row(current, source, donor, site, panel.sites)
            trial_rows[founder, block] = current.rows
            entries.append((block, source, site, panel.sites, donor, None, None))
    suffix = slice(block + bool(site), None)
    trial_rows[[a, b], suffix] = rows[[b, a], suffix]
    return trial_rows, trial_panels, trial_latent, entries


def site_exchange_pass(
    rows: np.ndarray,
    panels: Sequence[PreparedPanel],
    latent: Sequence[np.ndarray | None],
    evidence: np.ndarray,
    kept: np.ndarray,
    hazards: np.ndarray,
    eligible: np.ndarray,
    build: Callable[[Sequence[PreparedPanel], Sequence[np.ndarray | None]], Any],
    team: Any,
    *,
    row_capacity: int = LEAF_ROW_CAPACITY,
    reset_rate: float = DEFAULT_RESET_RATE,
) -> tuple[np.ndarray, list[PreparedPanel], list[np.ndarray | None], list[tuple], dict[str, Any]]:
    """Offer up to 2K priced cuts per round and commit the best supported gain under the exact objective.

    Inputs and return values follow exchange_pass. A splice entry carries the donor row instead of alleles (both
    allele items None): a splice row copies every field of its two rows, the released calls included.
    eligible is a bool mask of component-local sites permitted by release families. Each round counts passing
    coarse cuts that the family or capacity rule excludes.
    """
    rows = np.ascontiguousarray(rows, np.int64)
    panels, latent = list(panels), list(latent)
    founders = len(rows)
    report: dict[str, Any] = dict(rounds=[], accepted=[], F_committed=None)
    entries_out: list[tuple] = []
    if not offers_site_exchange(founders, np.count_nonzero(kept)):
        return rows, panels, latent, entries_out, report
    offsets = np.concatenate([[0], np.cumsum([panel.sites for panel in panels])])
    evidence, kept, hazards = frozen(evidence, np.float32), frozen(kept, np.bool_), frozen(hazards, np.float64)
    eligible_arr = np.asarray(eligible, dtype=np.bool_)
    block_starts = np.zeros(len(kept), dtype=np.bool_)
    start_sites = offsets[:-1]
    block_starts[start_sites[start_sites < len(kept)]] = True
    objective = np.flatnonzero(kept)
    obj_boundary_blocks: dict[int, int] = {}
    if len(objective) > 1:
        obj_blocks = np.searchsorted(offsets, objective, side="right") - 1
        for c in (np.flatnonzero(obj_blocks[1:] != obj_blocks[:-1]) + 1).tolist():
            obj_boundary_blocks[int(objective[c])] = int(obj_blocks[c])
    effective_eligible = eligible_arr
    if obj_boundary_blocks:
        effective_eligible = eligible_arr.copy()
        for obj_site, blk in obj_boundary_blocks.items():
            if bool(eligible_arr[int(offsets[blk])]):
                effective_eligible[obj_site] = True
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    while True:
        haps = coded_alleles(panels, rows, latent)
        capacity_allowed = np.ones(len(kept), dtype=bool)
        for block, panel in enumerate(panels):
            if panel.rows + 2 > row_capacity:
                capacity_allowed[offsets[block] + 1 : offsets[block + 1]] = False
        for obj_site, blk in obj_boundary_blocks.items():
            if bool(eligible_arr[int(offsets[blk])]):
                capacity_allowed[obj_site] = True
        offered, skipped_family, skipped_capacity = _priced_site_candidates(
            haps,
            evidence,
            kept,
            hazards,
            effective_eligible,
            capacity_allowed,
            reset_rate=reset_rate,
            is_block_start=block_starts,
        )
        record: dict[str, Any] = dict(
            offered=len(offered), scored=0, passing=0,
            skipped_capacity=skipped_capacity, skipped_family=skipped_family,
            pricing_disagreements=[], F=None,
        )
        report["rounds"].append(record)
        trials = []
        for a, b, site, priced_gain, priced_without_top in offered:
            block = int(np.searchsorted(offsets, site, side="right") - 1)
            local = int(site - offsets[block])
            if local > 0 and site in obj_boundary_blocks and bool(eligible_arr[int(offsets[block])]):
                site = int(offsets[block])
                local = 0
            trials.append((a, b, site, block, local, priced_gain, priced_without_top))

        committed = report["F_committed"]
        if not trials and committed is None:
            break
        engine = build(panels, latent)
        base = np.asarray(engine.per_sample(rows, team), np.float64)
        current = panel_objective(base)
        record["F"] = current
        if committed is not None:
            report["accepted"][-1]["F_recheck"] = current
            if current < committed - floor:
                raise InvariantError("a site exchange commitment lowered the exact objective")

        passing_trials = []
        for a, b, site, block, local, priced_gain, priced_without_top in trials:
            trial = _site_trial(rows, panels, latent, a, b, block, local)
            trial_rows, trial_panels, trial_latent, entries = trial
            scorer = build(trial_panels, trial_latent) if entries else engine
            scores = np.asarray(scorer.per_sample(trial_rows, team), np.float64)
            delta = scores - base
            gain = float(delta.sum())
            without_top = gain - float(delta.max())
            if max(abs(priced_gain - gain), abs(priced_without_top - without_top)) > floor:
                record["pricing_disagreements"].append(dict(
                    site=site, rows=[a, b], priced_gain=priced_gain, gain=gain,
                    priced_gain_without_top=priced_without_top, gain_without_top=without_top,
                ))
            record["scored"] += 1
            if gain > floor and without_top > floor:
                record["passing"] += 1
                accepted = dict(
                    site=site, block=block, block_site=local, rows=[a, b],
                    samples=int(np.count_nonzero(delta > floor)), gain=gain,
                    priced_gain=priced_gain, priced_gain_without_top=priced_without_top,
                    gain_without_top=without_top, F_before=current, F_after=panel_objective(scores),
                    round=len(report["rounds"]) - 1,
                )
                passing_trials.append((gain, bool(entries), a, b, site, trial, accepted))
        if not passing_trials:
            break
        gains = [float(item[0]) for item in passing_trials]
        f_scale = max(
            max(abs(float(item[6]["F_before"])), abs(float(item[6]["F_after"])))
            for item in passing_trials
        )
        tie_q = ties.quantum("refine_F", f_scale)
        cls_res = ties.tie_classes(gains, tie_q, descending=True)
        win_cls = int(cls_res.classes[cls_res.winner])
        if float(cls_res.spans[win_cls]) > ties.WIDE_CLASS_QUANTA * tie_q:
            top_gain = max(gains)
            top_class = [item for item in passing_trials if item[0] >= top_gain - tie_q]
        else:
            top_class = [passing_trials[int(i)] for i in cls_res.members(win_cls)]
        if len(top_class) == 1:
            _, _, _, _, _, (rows, panels, latent, entries), accepted = top_class[0]
        else:
            objective = np.flatnonzero(kept)
            m_sites = len(objective)
            haps_kept = np.ascontiguousarray(np.where(haps[:, objective] >= 0, haps[:, objective], -1), dtype=np.int8)
            base_digests = [_row_mirror_digest(haps_kept[k]) for k in range(founders)]

            def _site_tie_key(item):
                _, has_entries, a_i, b_i, site_i, _, _ = item
                obj_cut = int(np.searchsorted(objective, site_i))
                ra = np.concatenate((haps_kept[a_i, :obj_cut], haps_kept[b_i, obj_cut:]))
                rb = np.concatenate((haps_kept[b_i, :obj_cut], haps_kept[a_i, obj_cut:]))
                digests = list(base_digests)
                digests[a_i] = _row_mirror_digest(ra)
                digests[b_i] = _row_mirror_digest(rb)
                return (1 if has_entries else 0, _panel_mirror_digest(digests), abs(2 * obj_cut - m_sites))

            _, _, _, _, _, (rows, panels, latent, entries), accepted = min(top_class, key=_site_tie_key)
        if entries:
            commit = getattr(build, "commit", None)
            if commit is not None:
                commit(panels, latent)
        entries_out.extend(entries)
        report["accepted"].append(accepted)
        report["F_committed"] = accepted["F_after"]
    return rows, panels, latent, entries_out, report


__all__ = [
    "SITE_EXCHANGE_MAX_COARSE_MORGANS",
    "SITE_EXCHANGE_MAX_COARSE_SITES",
    "candidates",
    "coded_alleles",
    "released_alleles",
    "exchange_pass",
    "exchange_row",
    "extended_identity",
    "is_copy",
    "locked_partners",
    "offers_site_exchange",
    "paint",
    "pair_tables",
    "site_exchange_coarse_grid",
    "site_exchange_pass",
    "site_exchange_prices",
    "spliced_identity",
    "with_exchange_row",
    "with_splice_row",
]
