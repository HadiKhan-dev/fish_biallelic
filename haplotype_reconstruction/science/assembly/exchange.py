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
   cohort gain, then repaint and derive the candidates again. Gains within the tie quantum are tied and are ordered
   by mirror- and allele-swap-invariant keys, never by (v, start, stop, w): the stretch nearest the middle (in kept
   sites, then in sites), the shortest stretch, then the content digest of the resulting panel.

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
import heapq
import inspect
import itertools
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

from .pairs import transition
from .prepared import ASSEMBLY_CODES
from .parameters import (
    EXCHANGE_MAX_ANCHORS_PER_RUN as _EXCHANGE_MAX_ANCHORS_PER_RUN,
    EXCHANGE_MAX_ROUNDS_BASE as _EXCHANGE_MAX_ROUNDS_BASE,
    EXCHANGE_MAX_ROUNDS_LOG_FACTOR as _EXCHANGE_MAX_ROUNDS_LOG_FACTOR,
    EXCHANGE_MAX_SITES_PER_FOUNDER as _EXCHANGE_MAX_SITES_PER_FOUNDER,
    EXCHANGE_PAINT_TIE_TOL as _PAINT_TIE_TOL,
    EXCHANGE_TRIAL_BATCH_BYTES as _EXCHANGE_TRIAL_BATCH_BYTES,
    SITE_EXCHANGE_COARSE_SNAP_REL as _COARSE_SNAP_REL,
    SITE_EXCHANGE_GAIN_BATCH_BYTES as _SITE_GAIN_BATCH_BYTES,
    SITE_EXCHANGE_MAX_COARSE_MORGANS,
    SITE_EXCHANGE_MAX_COARSE_SITES,
    SITE_EXCHANGE_PRICE_CHUNK_BYTES as _SITE_PRICE_CHUNK_BYTES,
    SITE_EXCHANGE_SHORTLIST_PER_FOUNDER,
)
from .refinement.component_workspace import LEAF_ROW_CAPACITY, coded_leaf, frozen
from .refinement.gains import exchange_pairs, pair_index
from .refinement.objective import (
    backward_sites,
    forward_sites,
    pair_code7,
    pair_dosages,
    row_max,
    unordered_pairs,
)
from .refinement.parameters import ACCEPTANCE_GAIN_FLOOR, DEFAULT_RESET_RATE
from .refinement.reductions import panel_objective
from .refinement.window import (
    _LOCAL_PROBE,
    _hazard_sum_direct,
    _ro_win,
    capacity,
    cover,
    gap_cost,
    informative_at,
    sites_of,
)
from .site_viterbi import (
    CHECKPOINT_MIN_STEP,
    collect_active_sites,
    collect_active_sites_rho,
    decode_sample_active,
    forward_backward_sample_active,
    precompute_adj_step_cost,
    site_emissions,
)


@kernel(overloads="i16[2]:?", cache=True, nogil=True)
def _coded_neg_class_sizes(arr):
    """Compute per-cell negative-code class multiplicities and boolean mask of columns with shared negatives."""
    n_rows, n_sites = arr.shape
    cls_size = np.zeros((n_rows, n_sites), dtype=np.int16)
    shared_col = np.zeros(n_sites, dtype=np.bool_)
    for j in range(n_sites):
        n_neg = 0
        for r in range(n_rows):
            if arr[r, j] < 0:
                n_neg += 1
        if n_neg == 0:
            continue
        if n_neg == 1:
            for r in range(n_rows):
                if arr[r, j] < 0:
                    cls_size[r, j] = np.int16(1)
                    break
            continue
        has_shared = False
        for r in range(n_rows):
            vr = arr[r, j]
            if vr < 0:
                cnt = np.int16(1)
                for r2 in range(n_rows):
                    if r2 != r and arr[r2, j] == vr:
                        cnt += np.int16(1)
                cls_size[r, j] = cnt
                if cnt > 1:
                    has_shared = True
        if has_shared:
            shared_col[j] = True
    return cls_size, shared_col


def _mirror_row_order(haps: np.ndarray) -> np.ndarray:
    """int64[K] permutation ordering founder rows canonically under mirror reversal, global 0/1 allele swap,
    founder permutation, and negative-code relabeling.

    Forms each row's Klein 4-group orbit under ``0 <-> 1`` complementation (collapsing negatives to ``-1`` paired
    with per-site negative-class multiplicities and 1-WL shared-negative partner profiles when coded negatives
    ``< -1`` are present) and chromosome reversal. Equal-orbit row ties are broken by the lexicographically
    smallest global orientation (including shared-negative co-membership adjacency across placed rows).
    """
    arr = np.ascontiguousarray(haps, dtype=np.int16)
    n_rows = arr.shape[0]
    if n_rows <= 1:
        return np.arange(n_rows, dtype=np.int64)
    n_sites = arr.shape[1]
    has_coded_neg = bool(np.any(arr < -1))
    norm = np.where(arr < 0, -1, arr).astype(np.int8)
    flipped = np.where(norm >= 0, np.int8(1) - norm, np.int8(-1)).astype(np.int8)
    shared_sites: list[int] = []
    site_classes: list[list[list[int]]] = []
    row_shared_fwd: list[list[tuple[int, int]]] = [[] for _ in range(n_rows)]
    if has_coded_neg:
        cls_size, shared_col_mask = _coded_neg_class_sizes(arr)
        shared_cols = np.flatnonzero(shared_col_mask)
        if len(shared_cols):
            sub_arr = arr[:, shared_cols]
            sub_cls = cls_size[:, shared_cols]
            for s_idx, j_raw in enumerate(shared_cols.tolist()):
                col_vals = sub_arr[:, s_idx].tolist()
                col_sz = sub_cls[:, s_idx].tolist()
                groups: dict[int, int] = {}
                cls_list: list[list[int]] = []
                for r in range(n_rows):
                    v = col_vals[r]
                    if v < 0 and col_sz[r] > 1:
                        c_id = groups.get(v)
                        if c_id is None:
                            c_id = len(cls_list)
                            groups[v] = c_id
                            cls_list.append([r])
                        else:
                            cls_list[c_id].append(r)
                        row_shared_fwd[r].append((s_idx, c_id))
                if cls_list:
                    shared_sites.append(int(j_raw))
                    site_classes.append(cls_list)
        base_frames = []
        for r in range(n_rows):
            nf = norm[r].tobytes()
            nr = norm[r, ::-1].tobytes()
            ff = flipped[r].tobytes()
            fr = flipped[r, ::-1].tobytes()
            sf = cls_size[r].astype("<i2", copy=False).tobytes()
            sr = cls_size[r, ::-1].astype("<i2", copy=False).tobytes()
            base_frames.append(((nf, sf), (nr, sr), (ff, sf), (fr, sr)))
        if shared_sites:
            # 1-WL color refinement per Klein orientation using sparse per-row shared-negative incidence lists
            # and per-equivalence-class color multisets (exact match to dense scan, O(sum |members|) per round).
            row_shared_rev = [list(reversed(entries)) for entries in row_shared_fwd]
            pos_rev = [n_sites - 1 - j for j in shared_sites]
            frames_by_ori: list[list[object]] = [[] for _ in range(4)]
            for ori in range(4):
                is_rev = ori in (1, 3)
                base_ori = [base_frames[r][ori] for r in range(n_rows)]
                uniq = sorted(set(base_ori))
                rank_map = {k: i for i, k in enumerate(uniq)}
                colors = [rank_map[v] for v in base_ori]
                row_inc = row_shared_rev if is_rev else row_shared_fwd
                pos_table = pos_rev if is_rev else shared_sites
                profiles: list[tuple[tuple[int, tuple[int, ...]], ...]] = [() for _ in range(n_rows)]
                for _ in range(n_rows):
                    cls_sigs = [
                        [tuple(sorted(colors[p] for p in members)) for members in cls_list]
                        for cls_list in site_classes
                    ]
                    next_profiles = [
                        tuple((pos_table[s_idx], cls_sigs[s_idx][c_id]) for s_idx, c_id in row_inc[r])
                        if row_inc[r]
                        else ()
                        for r in range(n_rows)
                    ]
                    combined = [(colors[r], next_profiles[r]) for r in range(n_rows)]
                    c_uniq = sorted(set(combined))
                    c_map = {k: i for i, k in enumerate(c_uniq)}
                    next_colors = [c_map[v] for v in combined]
                    profiles = next_profiles
                    if len(c_uniq) == len(uniq):
                        break
                    uniq = c_uniq
                    colors = next_colors
                frames_by_ori[ori] = [(base_ori[r], profiles[r]) for r in range(n_rows)]
            frames = [tuple(frames_by_ori[ori][r] for ori in range(4)) for r in range(n_rows)]
        else:
            frames = base_frames
    else:
        frames = []
        for r in range(n_rows):
            nf = norm[r].tobytes()
            nr = norm[r, ::-1].tobytes()
            ff = flipped[r].tobytes()
            fr = flipped[r, ::-1].tobytes()
            frames.append((nf, nr, ff, fr))
    keys = [tuple(sorted(variants)) for variants in frames]
    ranked = sorted(range(n_rows), key=keys.__getitem__)
    if not any(keys[i] == keys[j] for i, j in zip(ranked, ranked[1:], strict=False)):
        return np.asarray(ranked, dtype=np.int64)

    # Precompute sparse pairwise shared-negative site tuples once across all 4 orientations (exact).
    pair_fwd: dict[tuple[int, int], tuple[int, ...]] = {}
    pair_rev: dict[tuple[int, int], tuple[int, ...]] = {}
    neighbors: list[set[int]] = [set() for _ in range(n_rows)]
    if shared_sites:
        pair_lists: dict[tuple[int, int], list[int]] = {}
        for s_idx, cls_list in enumerate(site_classes):
            j = shared_sites[s_idx]
            for members in cls_list:
                m_len = len(members)
                for a_i in range(m_len):
                    ra = members[a_i]
                    for b_i in range(a_i + 1, m_len):
                        rb = members[b_i]
                        pair = (ra, rb) if ra < rb else (rb, ra)
                        pair_lists.setdefault(pair, []).append(j)
        for pair, hits in pair_lists.items():
            pair_fwd[pair] = tuple(hits)
            pair_rev[pair] = tuple(n_sites - 1 - j for j in reversed(hits))
            neighbors[pair[0]].add(pair[1])
            neighbors[pair[1]].add(pair[0])

    best = None
    best_order = ranked
    for orientation in range(4):
        content = [row[orientation] for row in frames]
        if shared_sites:
            pair_hits = pair_rev if orientation in (1, 3) else pair_fwd
            # Stable sort by the static primary keys (keys[i], content[i]); co-membership only breaks ties
            # inside equal-(keys, content) buckets, avoiding O(K^3 * |shared|) Python scans on untied rows.
            grouped = sorted(ranked, key=lambda i: (keys[i], content[i]))
            order: list[int] = []
            pos_of = [-1] * n_rows
            g_start = 0
            while g_start < n_rows:
                g_key = (keys[grouped[g_start]], content[grouped[g_start]])
                g_end = g_start + 1
                while g_end < n_rows and (keys[grouped[g_end]], content[grouped[g_end]]) == g_key:
                    g_end += 1
                if g_end - g_start == 1:
                    chosen = grouped[g_start]
                    pos_of[chosen] = len(order)
                    order.append(chosen)
                else:
                    bucket = grouped[g_start:g_end]
                    while bucket:
                        def _co_key(i: int):
                            nbrs = neighbors[i]
                            if not nbrs:
                                return ()
                            co = []
                            for p_row in nbrs:
                                p_slot = pos_of[p_row]
                                if p_slot >= 0:
                                    pair = (i, p_row) if i < p_row else (p_row, i)
                                    co.append((p_slot, pair_hits[pair]))
                            if len(co) > 1:
                                co.sort(key=lambda item: item[0])
                            return tuple(co)

                        chosen = min(bucket, key=_co_key)
                        pos_of[chosen] = len(order)
                        order.append(chosen)
                        bucket.remove(chosen)
                g_start = g_end
            adj = []
            for u in range(n_rows):
                ru = order[u]
                if not neighbors[ru]:
                    continue
                for v in range(u + 1, n_rows):
                    rv = order[v]
                    hits = pair_hits.get((ru, rv) if ru < rv else (rv, ru))
                    if hits is not None:
                        adj.append((u, v, hits))
            panel = (tuple(content[i] for i in order), tuple(adj))
        else:
            order = sorted(ranked, key=lambda i: (keys[i], content[i]))
            panel = tuple(content[i] for i in order)
        if best is None or panel < best:
            best = panel
            best_order = order
    return np.asarray(best_order, dtype=np.int64)


def _flip_row(row: np.ndarray) -> np.ndarray:
    """Complement called 0/1 alleles in a 1-D int8 allele row while leaving negative uncalled entries unchanged."""
    arr = np.ascontiguousarray(row, dtype=np.int8)
    return np.where(arr >= 0, np.int8(1) - arr, arr).astype(np.int8)


def _row_mirror_digest(row: np.ndarray) -> bytes:
    """Mirror-invariant SHA-256 digest of one 1-D int8 allele row."""
    arr = np.ascontiguousarray(row, dtype=np.int8)
    fwd = arr.tobytes()
    rev = arr[::-1].tobytes()
    return hashlib.sha256((fwd + rev) if fwd <= rev else (rev + fwd)).digest()


def _panel_mirror_digest(row_digests: Sequence[bytes]) -> bytes:
    """Row-order- and mirror-invariant SHA-256 digest of a collection of row digests."""
    return hashlib.sha256(b"".join(sorted(row_digests))).digest()


def _panel_swap_mirror_digest(row_digests_0: Sequence[bytes], row_digests_1: Sequence[bytes]) -> bytes:
    """Row-order-, mirror-, and global 0/1-swap-invariant SHA-256 digest of a panel/pair."""
    d0 = _panel_mirror_digest(row_digests_0)
    d1 = _panel_mirror_digest(row_digests_1)
    return d0 if d0 <= d1 else d1


def _pair_swap_mirror_digest(haps_kept: np.ndarray, a: int, b: int, obj_cut: int) -> bytes:
    """Mirror-, row-order-, and global 0/1-swap-invariant digest of the two founder rows produced by swapping
    (a, b) at ``obj_cut``."""
    ra = np.concatenate((haps_kept[a, :obj_cut], haps_kept[b, obj_cut:]))
    rb = np.concatenate((haps_kept[b, :obj_cut], haps_kept[a, obj_cut:]))
    d0 = (_row_mirror_digest(ra), _row_mirror_digest(rb))
    d1 = (_row_mirror_digest(_flip_row(ra)), _row_mirror_digest(_flip_row(rb)))
    return _panel_swap_mirror_digest(d0, d1)


@kernel(overloads="f32[1]:ro, f64[1]", cache=True, inline="always")
def _site_terms(likelihood, terms):
    """Robust log terms of the seven pair classes at one informative objective site."""
    site_emissions(np.float64(likelihood[0]), np.float64(likelihood[1]), np.float64(likelihood[2]), True, terms)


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


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _score_active_path(path, active, step_cost, count, haps, evidence, s, first, second, e):
    """Exact 1+2-switch Viterbi score of ``path[:count]`` on sample ``s``'s ``active[:count]`` sites."""
    f0 = np.int64(active[0])
    _site_terms(evidence[s, f0], e)
    prev = np.int64(path[0])
    total = e[pair_code7(haps[first[prev], f0], haps[second[prev], f0])]
    for idx in range(1, count):
        cur = np.int64(path[idx])
        if prev != cur:
            a1, b1 = first[prev], second[prev]
            a2, b2 = first[cur], second[cur]
            c = step_cost[idx]
            if a1 == a2 or a1 == b2 or b1 == a2 or b1 == b2:
                total -= c
            else:
                total -= 2.0 * c
        f = np.int64(active[idx])
        _site_terms(evidence[s, f], e)
        total += e[pair_code7(haps[first[cur], f], haps[second[cur], f])]
        prev = cur
    return total


@kernel(
    overloads="i64, i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, f64[1], f64*2, i64[1], b[1], i64, i64[1]*2, i64, i16[2]",
    cache=True,
    nogil=True,
)
def _paint_viterbi_sample(
    s,
    haps,
    evidence,
    kept,
    hazards,
    adj_step_cost,
    one_minus_inv_k,
    log_k,
    empty_cols,
    empty_partial,
    pairs,
    first,
    second,
    sites,
    states,
):
    """Fill one sample's mirror-symmetric maximum-path state row (outlined from _paint_viterbi)."""
    active = np.empty(sites, np.int32)
    step_cost = np.empty(sites, np.float64)
    count = collect_active_sites(
        evidence, s, empty_cols, False, kept, hazards, adj_step_cost, 0.0, one_minus_inv_k, log_k, active, step_cost
    )
    if count == 0:
        return
    step = int(math.sqrt(float(count)))
    if step < CHECKPOINT_MIN_STEP:
        step = CHECKPOINT_MIN_STEP
    direct = count <= step
    n_ckpt = 1 if direct else (count - 1) // step + 1
    seg_len = count if direct else step + 1
    ckpt = np.empty((n_ckpt, pairs), np.float64)
    seg_back = np.empty((seg_len, pairs), np.int16)
    path_fwd = np.empty(count, np.int16)
    fwd_end_max, had_tie = decode_sample_active(
        haps, evidence, s, empty_cols, np.bool_(False), empty_partial, np.bool_(False),
        active, step_cost, np.int64(count), np.int64(step), np.bool_(False), np.bool_(True), np.bool_(True), ckpt, seg_back, path_fwd,
    )

    # Only when a tie occurred on a multi-site sample: run checkpointed reversed Viterbi and pick symmetrically.
    if had_tie and count >= 2:
        path_bwd = np.empty(count, np.int16)
        end_max, _ = decode_sample_active(
            haps, evidence, s, empty_cols, np.bool_(False), empty_partial, np.bool_(False),
            active, step_cost, np.int64(count), np.int64(step), np.bool_(True), np.bool_(False), np.bool_(True), ckpt, seg_back, path_bwd,
        )
        chosen = path_fwd
        if (
            _lex_cmp_path(path_fwd, False, path_bwd, False) != 0
            and _lex_cmp_path(path_fwd, False, path_bwd, True) == 0
        ):
            # Exact mirror-image ties share identical (min(p, p[::-1]), max(p, p[::-1])) keys. Splice at
            # the midpoint into palindromic q1, q2, verify optimality, and pick min(q1, q2).
            mid = count // 2
            q1 = np.empty(count, np.int16)
            q2 = np.empty(count, np.int16)
            for idx in range(mid):
                q1[idx] = path_fwd[idx]
                q2[idx] = path_bwd[idx]
            for idx in range(mid, count):
                q1[idx] = path_bwd[idx]
                q2[idx] = path_fwd[idx]
            e = np.empty(7, np.float64)
            s_q1 = _score_active_path(q1, active, step_cost, count, haps, evidence, s, first, second, e)
            s_q2 = _score_active_path(q2, active, step_cost, count, haps, evidence, s, first, second, e)
            s_opt = fwd_end_max if fwd_end_max >= end_max else end_max
            tol_q = _PAINT_TIE_TOL * (1.0 + abs(s_opt)) if np.isfinite(s_opt) else 0.0
            q1_ok = s_q1 >= s_opt - tol_q
            q2_ok = s_q2 >= s_opt - tol_q
            if q1_ok and q2_ok:
                chosen = q2 if _lex_cmp_path(q2, False, q1, False) < 0 else q1
            elif q1_ok:
                chosen = q1
            elif q2_ok:
                chosen = q2
            elif _prefer_second_path(path_fwd, path_bwd):
                chosen = path_bwd
        elif _prefer_second_path(path_fwd, path_bwd):
            chosen = path_bwd
        path_fwd = chosen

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


@kernel(overloads="i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro", parallel=True, nogil=True, cache=True)
def _paint_viterbi(haps, evidence, kept, hazards):
    """int16 (S, L): maximum-path unordered founder-pair states under the refinement objective with exact
    chromosome-mirror-symmetric tie breaking and symmetric uninformative-gap interpolation.

    Delegates single-direction adaptive ``O(sqrt(L))`` checkpointed Viterbi (``step = max(256, isqrt(count))``,
    ``<0.5 GB`` total across 76 threads at K=30, L=1M) to :func:`.site_viterbi.decode_sample_active` (A20-10).
    """
    founders, sites = haps.shape
    samples = evidence.shape[0]
    pairs = founders * (founders + 1) // 2
    first, second = unordered_pairs(founders)
    states = np.full((samples, sites), -1, np.int16)
    if sites == 0 or founders == 0 or samples == 0:
        return states
    one_minus_inv_k = 1.0 - 1.0 / founders
    log_k = math.log(float(founders))
    adj_step_cost = precompute_adj_step_cost(sites, hazards, 0.0, one_minus_inv_k, log_k)
    empty_cols = np.empty(0, np.int64)
    empty_partial = np.empty(0, np.bool_)
    for s in prange(samples):
        _paint_viterbi_sample(
            np.int64(s), haps, evidence, kept, hazards, adj_step_cost, one_minus_inv_k, log_k,
            empty_cols, empty_partial, pairs, first, second, sites, states,
        )
    return states


@kernel(overloads="i16[2], i16[1]:ro", parallel=True, nogil=True, cache=True)
def _remap_states_inplace(states, state_map):
    """Map non-negative int16 pair states through ``state_map`` in place, preserving -1 for uninformative cells."""
    samples, sites = states.shape
    for s in prange(samples):
        for j in range(sites):
            v = states[s, j]
            if v >= 0:
                states[s, j] = state_map[v]
            else:
                states[s, j] = np.int16(-1)


def paint(haps, evidence, kept, hazards):
    """int16 (S, L): the unordered founder-pair state (objective.unordered_pairs order) of every sample's maximum
    path under the refinement objective, canonicalising founder row order by mirror-invariant content key before
    running ``_paint_viterbi`` and unmapping states back to the caller's founder row indices."""
    haps_ro = frozen(haps, np.int16)
    evidence_ro = frozen(evidence, np.float32)
    kept_ro = frozen(kept, np.bool_)
    hazards_ro = frozen(hazards, np.float64)
    founders = haps_ro.shape[0]
    if founders > 255:
        raise InvariantError("exchange.paint int16 pair states support at most 255 founders")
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
    state_map = frozen((lo * founders - lo * (lo - 1) // 2 + (hi - lo)).astype(np.int16), np.int16)
    _remap_states_inplace(canon_states, state_map)
    return canon_states


paint.kernel_declaration = _paint_viterbi.kernel_declaration  # type: ignore[attr-defined]
paint.overloads = _paint_viterbi.overloads  # type: ignore[attr-defined]


# Posterior lock and candidate thresholds (D05-18): purity > 0.5 guarantees unique locked partner with zero tie-break.
_POSTERIOR_LOCK_PURITY = 0.85
_POSTERIOR_LOCK_MIN_USE = 0.50
_POSTERIOR_MEMBER_MIN_PROB = 0.25


@kernel(
    overloads="i64, i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1], b[1], i64*2, i16[2], f32[2], i16[2], f32[2]",
    nogil=True,
    cache=True,
)
def _paint_posterior_sample(
    s,
    haps,
    evidence,
    kept,
    hazards,
    empty_cols,
    empty_partial,
    pairs,
    sites,
    states,
    state_prob,
    alt_states,
    alt_prob,
):
    """Exact checkpointed O(K^2 L) forward-backward marginal painting for sample ``s`` (D05-18)."""
    active = np.empty(sites, np.int32)
    step_rho = np.empty(sites, np.float64)
    count = collect_active_sites_rho(evidence, s, empty_cols, False, kept, hazards, active, step_rho)
    if count == 0:
        return
    step = int(math.sqrt(float(count)))
    if step < CHECKPOINT_MIN_STEP:
        step = CHECKPOINT_MIN_STEP
    direct = count <= step
    n_ckpt = 1 if direct else (count - 1) // step + 1
    seg_len = count if direct else step
    ckpt = np.empty((n_ckpt, pairs), np.float64)
    seg_alpha = np.empty((seg_len, pairs), np.float64)
    top1 = np.empty(count, np.int16)
    p1 = np.empty(count, np.float32)
    top2 = np.empty(count, np.int16)
    p2 = np.empty(count, np.float32)
    forward_backward_sample_active(
        haps, evidence, s, empty_cols, np.bool_(False), empty_partial, np.bool_(False),
        active, step_rho, np.int64(count), np.int64(step), ckpt, seg_alpha, top1, p1, top2, p2,
    )
    first_f = active[0]
    last_f = active[count - 1]
    for f in range(first_f + 1):
        states[s, f] = top1[0]
        state_prob[s, f] = p1[0]
        alt_states[s, f] = top2[0]
        alt_prob[s, f] = p2[0]
    for idx in range(count - 1):
        f1 = active[idx]
        f2 = active[idx + 1]
        st1, q1 = top1[idx], np.float64(p1[idx])
        at1, aq1 = top2[idx], np.float64(p2[idx])
        st2, q2 = top1[idx + 1], np.float64(p1[idx + 1])
        at2, aq2 = top2[idx + 1], np.float64(p2[idx + 1])
        states[s, f1] = st1
        state_prob[s, f1] = p1[idx]
        alt_states[s, f1] = at1
        alt_prob[s, f1] = p2[idx]
        span = float(f2 - f1)
        for f in range(f1 + 1, f2):
            wl = float(f2 - f) / span
            wr = float(f - f1) / span
            if st1 == st2:
                states[s, f] = st1
                state_prob[s, f] = np.float32(wl * q1 + wr * q2)
                if at1 == at2:
                    alt_states[s, f] = at1
                    alt_prob[s, f] = np.float32(wl * aq1 + wr * aq2)
                else:
                    v_l = wl * aq1
                    v_r = wr * aq2
                    if v_l > v_r + 1e-11:
                        alt_states[s, f] = at1
                        alt_prob[s, f] = np.float32(v_l)
                    elif v_r > v_l + 1e-11:
                        alt_states[s, f] = at2
                        alt_prob[s, f] = np.float32(v_r)
                    else:
                        alt_states[s, f] = np.int16(-1)
                        alt_prob[s, f] = np.float32(0.0)
            else:
                v_l = wl * q1
                v_r = wr * q2
                if v_l > v_r or (v_l == v_r and st1 <= st2):
                    states[s, f] = st1
                    state_prob[s, f] = np.float32(v_l)
                    alt_states[s, f] = st2
                    alt_prob[s, f] = np.float32(v_r)
                else:
                    states[s, f] = st2
                    state_prob[s, f] = np.float32(v_r)
                    alt_states[s, f] = st1
                    alt_prob[s, f] = np.float32(v_l)
    for f in range(last_f, sites):
        states[s, f] = top1[count - 1]
        state_prob[s, f] = p1[count - 1]
        alt_states[s, f] = top2[count - 1]
        alt_prob[s, f] = p2[count - 1]


@kernel(overloads="i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro", parallel=True, nogil=True, cache=True)
def _paint_posterior(haps, evidence, kept, hazards):
    """Exact forward-backward top-2 marginal unordered pair states and probabilities (D05-18)."""
    founders, sites = haps.shape
    samples = evidence.shape[0]
    pairs = founders * (founders + 1) // 2
    states = np.full((samples, sites), -1, np.int16)
    state_prob = np.zeros((samples, sites), np.float32)
    alt_states = np.full((samples, sites), -1, np.int16)
    alt_prob = np.zeros((samples, sites), np.float32)
    if sites == 0 or founders == 0 or samples == 0:
        return states, state_prob, alt_states, alt_prob
    empty_cols = np.empty(0, np.int64)
    empty_partial = np.empty(0, np.bool_)
    for s in prange(samples):
        _paint_posterior_sample(
            np.int64(s), haps, evidence, kept, hazards, empty_cols, empty_partial,
            np.int64(pairs), np.int64(sites), states, state_prob, alt_states, alt_prob,
        )
    return states, state_prob, alt_states, alt_prob


def posterior_paint(haps, evidence, kept, hazards):
    """Return ``(states, state_prob, alt_states, alt_prob)`` from exact forward-backward marginal posteriors (D05-18).

    Canonicalises founder row order by mirror-invariant content key before running ``_paint_posterior``
    and maps both ``states`` and ``alt_states`` back to the caller's founder indices.
    """
    haps_ro = frozen(haps, np.int16)
    evidence_ro = frozen(evidence, np.float32)
    kept_ro = frozen(kept, np.bool_)
    hazards_ro = frozen(hazards, np.float64)
    founders = haps_ro.shape[0]
    if founders > 255:
        raise InvariantError("exchange.posterior_paint int16 pair states support at most 255 founders")
    if founders <= 1 or haps_ro.shape[1] == 0:
        states, state_prob, alt_states, alt_prob = _paint_posterior(haps_ro, evidence_ro, kept_ro, hazards_ro)
        return (
            frozen(states, np.int16),
            frozen(state_prob, np.float32),
            frozen(alt_states, np.int16),
            frozen(alt_prob, np.float32),
        )
    order = _mirror_row_order(haps_ro)
    if np.array_equal(order, np.arange(founders, dtype=np.int64)):
        states, state_prob, alt_states, alt_prob = _paint_posterior(haps_ro, evidence_ro, kept_ro, hazards_ro)
        return (
            frozen(states, np.int16),
            frozen(state_prob, np.float32),
            frozen(alt_states, np.int16),
            frozen(alt_prob, np.float32),
        )
    canon_haps = frozen(haps_ro[order], np.int16)
    states, state_prob, alt_states, alt_prob = _paint_posterior(canon_haps, evidence_ro, kept_ro, hazards_ro)
    first_c, second_c = pair_tables(founders)
    oa = order[first_c]
    ob = order[second_c]
    lo = np.minimum(oa, ob)
    hi = np.maximum(oa, ob)
    state_map = frozen((lo * founders - lo * (lo - 1) // 2 + (hi - lo)).astype(np.int16), np.int16)
    _remap_states_inplace(states, state_map)
    _remap_states_inplace(alt_states, state_map)
    return (
        frozen(states, np.int16),
        frozen(state_prob, np.float32),
        frozen(alt_states, np.int16),
        frozen(alt_prob, np.float32),
    )


posterior_paint.kernel_declaration = _paint_posterior.kernel_declaration  # type: ignore[attr-defined]
posterior_paint.overloads = _paint_posterior.overloads  # type: ignore[attr-defined]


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


_PRIVATE_UNCALLED = np.int16(-32768)  # strictly below -2 - (LEAF_ROW_CAPACITY - 1) = -32767
_BWD_CKPT_ONE_LEVEL_BYTES = 128 << 20
_REFINE_ACC_BUDGET_BYTES = 256 << 20
_EXCHANGE_DELTA_BATCH_BYTES = 64 << 20
_EXCHANGE_MAX_VERIFY_REJECTIONS = 32
_EXCHANGE_FALLBACK_MAX_CANDIDATES = 4096
_INCREMENTAL_PRICER_BYTES = 192 << 20
_INCREMENTAL_BRACKET_CACHE_BYTES = 64 << 20
_WIN_SIG = "(f32[3]:ro, b[1]:ro, b[1]:ro, f64[1]:ro, f64[3], f64[3], i64[1], f32[2], i64[1], b)"


@kernel(overloads=f"f64[2], i8[2], i64*2, {_WIN_SIG}, i64*2, i64[1], i64*2, f64[3]", cache=True, parallel=True, nogil=True)
def _window_bwd_cuts_stretch(b_rows, dos, lo, hi, win, s0, s1, cuts, c_lo, c_hi, bwd_at_cuts):
    """Advance per-sample backward DP across [lo, hi) on ``win``, saving state at every ``cuts[c_lo:c_hi]``."""
    cover(win, lo, hi, s0, s1, np.bool_(False))
    states = b_rows.shape[1]
    founders = np.int64(1)
    while founders * (founders + 1) // 2 < states:
        founders += 1
    for s in prange(s0, s1):
        si = s - s0
        R = np.empty(founders, np.float64)
        e = np.empty(ASSEMBLY_CODES, np.float64)
        row = b_rows[si]
        cur_hi = hi
        for c in range(c_hi - 1, c_lo - 1, -1):
            cut = cuts[c]
            if cut < cur_hi:
                backward_sites(row, dos, lo, win, np.int64(s), cut, cur_hi, R, e)
            for q in range(states):
                bwd_at_cuts[si, c, q] = row[q]
            cur_hi = cut
        if lo < cur_hi:
            backward_sites(row, dos, lo, win, np.int64(s), lo, cur_hi, R, e)


@kernel(
    overloads=f"f64[2], i8[2], i64*2, {_WIN_SIG}, i64*2, i64[1]*3, i64*2, f64[3], i64[2], i64[1]*2, f64[2]",
    cache=True,
    parallel=True,
    nogil=True,
)
def _window_fwd_swaps_stretch(
    f_rows, dos, lo, hi, win, s0, s1, cuts, offsets, trials, c_lo, c_hi, bwd_at_cuts, index, pa, pb, out_scores
):
    """Advance per-sample forward DP across [lo, hi) on ``win`` and score every suffix swap at ``cuts[c_lo:c_hi]``."""
    cover(win, lo, hi, s0, s1, np.bool_(False))
    states = f_rows.shape[1]
    founders = len(index)
    for s in prange(s0, s1):
        si = s - s0
        R = np.empty(founders, np.float64)
        e = np.empty(ASSEMBLY_CODES, np.float64)
        joint = np.empty(states, np.float64)
        top = np.empty((founders, 3), np.int64)
        row = f_rows[si]
        cur_lo = lo
        for c in range(c_lo, c_hi):
            cut = cuts[c]
            if cur_lo < cut:
                forward_sites(row, dos, lo, win, np.int64(s), cur_lo, cut, R, e)
            left = offsets[c]
            right = offsets[c + 1]
            m = right - left
            if m > 0:
                gains = np.empty(m, np.float64)
                base_val = _price_cut_inplace(row, bwd_at_cuts[si, c], index, pa, pb, trials[left:right], gains, joint, top)
                for k in range(m):
                    out_scores[si, left + k] = base_val + gains[k]
            cur_lo = cut
        if cur_lo < hi:
            forward_sites(row, dos, lo, win, np.int64(s), cur_lo, hi, R, e)


def window_score_suffix_swaps(alleles, win, samples: int, cuts: np.ndarray, offsets: np.ndarray, trials: np.ndarray) -> np.ndarray:
    """Exact per-sample scores ``float64[samples, len(trials)]`` (without normalisers) for suffix swaps on ``win``."""
    founders, sites = alleles.shape
    n_trials = len(trials)
    n_cuts = len(cuts)
    out = np.empty((samples, n_trials), np.float64)
    if samples == 0 or n_trials == 0 or n_cuts == 0:
        return out
    ro_win = _ro_win(win)
    states = founders * (founders + 1) // 2
    first, second = unordered_pairs(founders)
    index = pair_index(founders)
    pa, pb = exchange_pairs(founders)
    step = max(1, min(int(capacity(ro_win)), max(1, (32 << 20) // max(1, states))))
    cuts_c = np.ascontiguousarray(cuts, np.int64)
    offsets_c = np.ascontiguousarray(offsets, np.int64)
    trials_c = np.ascontiguousarray(trials, np.int64)
    s_batch = min(samples, max(1, (64 << 20) // max(1, n_cuts * states * 8)))
    # Precompute stretches once; if resident and small enough, reuse one dosage table for both passes.
    stretches = [(lo, min(sites, lo + step)) for lo in range(0, sites, step)]
    single_dos = pair_dosages(alleles, first, second, 0, sites) if len(stretches) == 1 else None
    for s0 in range(0, samples, s_batch):
        s1 = min(samples, s0 + s_batch)
        n_s = s1 - s0
        bwd_at_cuts = np.empty((n_s, n_cuts, states), np.float64)
        b_rows = np.zeros((n_s, states), np.float64)
        for lo, hi in reversed(stretches):
            c_lo = int(np.searchsorted(cuts_c, lo, side="left"))
            c_hi = int(np.searchsorted(cuts_c, hi, side="left"))
            dos = single_dos if single_dos is not None else pair_dosages(alleles, first, second, lo, hi)
            _window_bwd_cuts_stretch(b_rows, dos, lo, hi, ro_win, s0, s1, cuts_c, c_lo, c_hi, bwd_at_cuts)
        f_rows = np.zeros((n_s, states), np.float64)
        sub_out = out[s0:s1]
        for lo, hi in stretches:
            c_lo = int(np.searchsorted(cuts_c, lo, side="left"))
            c_hi = int(np.searchsorted(cuts_c, hi, side="left"))
            dos = single_dos if single_dos is not None else pair_dosages(alleles, first, second, lo, hi)
            _window_fwd_swaps_stretch(
                f_rows, dos, lo, hi, ro_win, s0, s1, cuts_c, offsets_c, trials_c, c_lo, c_hi,
                bwd_at_cuts, index, pa, pb, sub_out,
            )
    return out


@kernel(overloads=f"f64[2], i8[2], i64*2, {_WIN_SIG}, i64*2, i64, f64[3], b", cache=True, parallel=True, nogil=True)
def _window_ckpts_stretch(rows, dos, lo, hi, win, s0, s1, ck_step, out_ck, backward):
    """Advance per-sample forward or backward DP across [lo, hi) on ``win``, recording checkpoints every ``ck_step``."""
    cover(win, lo, hi, s0, s1, np.bool_(False))
    states = rows.shape[1]
    founders = np.int64(1)
    while founders * (founders + 1) // 2 < states:
        founders += 1
    sites = sites_of(win)
    if not backward:
        first_ck = (lo + ck_step - 1) // ck_step
        last_ck = hi // ck_step
        for s in prange(s0, s1):
            si = s - s0
            R = np.empty(founders, np.float64)
            e = np.empty(ASSEMBLY_CODES, np.float64)
            row = rows[si]
            cur = lo
            for ck in range(first_ck, last_ck + 1):
                pos = ck * ck_step
                if pos > cur:
                    forward_sites(row, dos, lo, win, np.int64(s), cur, pos, R, e)
                    cur = pos
                for q in range(states):
                    out_ck[si, ck, q] = row[q]
            if hi > cur:
                forward_sites(row, dos, lo, win, np.int64(s), cur, hi, R, e)
            if hi == sites and hi % ck_step != 0:
                ck_end = (sites + ck_step - 1) // ck_step
                for q in range(states):
                    out_ck[si, ck_end, q] = row[q]
    else:
        first_ck = (lo + ck_step - 1) // ck_step
        last_ck = hi // ck_step
        ck_end = (sites + ck_step - 1) // ck_step
        for s in prange(s0, s1):
            si = s - s0
            R = np.empty(founders, np.float64)
            e = np.empty(ASSEMBLY_CODES, np.float64)
            row = rows[si]
            cur = hi
            if hi == sites and hi % ck_step != 0:
                for q in range(states):
                    out_ck[si, ck_end, q] = row[q]
            for ck in range(last_ck, first_ck - 1, -1):
                pos = ck * ck_step
                if pos < cur:
                    backward_sites(row, dos, lo, win, np.int64(s), pos, cur, R, e)
                    cur = pos
                for q in range(states):
                    out_ck[si, ck, q] = row[q]
            if lo < cur:
                backward_sites(row, dos, lo, win, np.int64(s), lo, cur, R, e)


@kernel(overloads=f"f64[2], i8[2], i64*2, {_WIN_SIG}, i64*2", cache=True, parallel=True, nogil=True)
def _window_fwd_only_stretch(rows, dos, lo, hi, win, s0, s1):
    """Advance per-sample forward DP across [lo, hi) on ``win``."""
    cover(win, lo, hi, s0, s1, np.bool_(False))
    states = rows.shape[1]
    founders = np.int64(1)
    while founders * (founders + 1) // 2 < states:
        founders += 1
    for s in prange(s0, s1):
        si = s - s0
        R = np.empty(founders, np.float64)
        e = np.empty(ASSEMBLY_CODES, np.float64)
        forward_sites(rows[si], dos, lo, win, np.int64(s), lo, hi, R, e)


@kernel(overloads="f64[2], f64[2], f64[1]", cache=True, parallel=True, nogil=True)
def _combine_fwd_bwd_max(fwd_rows, bwd_rows, out):
    """out[s] = max_q(fwd_rows[s, q] + bwd_rows[s, q])."""
    n_s, states = fwd_rows.shape
    for s in prange(n_s):
        best = -np.inf
        for q in range(states):
            val = fwd_rows[s, q] + bwd_rows[s, q]
            if val > best:
                best = val
        out[s] = best


@kernel(overloads="i16[2]:ro, i16[1]:ro, i64*4, i64[2], i8[2]", cache=True, nogil=True)
def _patch_dosages_founder(base_alleles, edit_codes, v_idx, lo_s, left, right, index, dos):
    """Patch only the ``founders`` pair dosage columns involving ``v_idx`` on ``[left, right)`` in-place."""
    founders = base_alleles.shape[0]
    for site in range(left, right):
        rel = site - lo_s
        va = edit_codes[site - left]
        dos[rel, index[v_idx, v_idx]] = np.int8(pair_code7(va, va))
        for u in range(founders):
            if u == v_idx:
                continue
            ua = base_alleles[u, site]
            q = index[u, v_idx] if u < v_idx else index[v_idx, u]
            dos[rel, q] = np.int8(pair_code7(va, ua))


def window_build_checkpoints(alleles: np.ndarray, win, samples: int, *, budget_bytes: int = 128 << 20):
    """Build reusable exact forward/backward boundary checkpoints on ``win`` for interval-edit verification."""
    founders, sites = alleles.shape
    states = founders * (founders + 1) // 2
    if samples == 0 or sites == 0:
        empty = np.zeros((samples, 1, states), np.float64)
        return 1, empty, empty, None
    ro_win = _ro_win(win)
    max_ck = max(2, budget_bytes // max(1, samples * states * 16))
    ck_step = max(16, (sites + max_ck - 2) // max(1, max_ck - 1))
    n_ck = (sites + ck_step - 1) // ck_step + 1
    fwd_ck = np.empty((samples, n_ck, states), np.float64)
    bwd_ck = np.empty((samples, n_ck, states), np.float64)
    first, second = unordered_pairs(founders)
    step = max(1, min(int(capacity(ro_win)), max(1, (32 << 20) // max(1, states))))
    stretches = [(lo, min(sites, lo + step)) for lo in range(0, sites, step)]
    single_dos = pair_dosages(alleles, first, second, 0, sites) if len(stretches) == 1 else None
    f_rows = np.zeros((samples, states), np.float64)
    for lo, hi in stretches:
        dos = single_dos if single_dos is not None else pair_dosages(alleles, first, second, lo, hi)
        _window_ckpts_stretch(f_rows, dos, lo, hi, ro_win, 0, samples, ck_step, fwd_ck, False)
    b_rows = np.zeros((samples, states), np.float64)
    for lo, hi in reversed(stretches):
        dos = single_dos if single_dos is not None else pair_dosages(alleles, first, second, lo, hi)
        _window_ckpts_stretch(b_rows, dos, lo, hi, ro_win, 0, samples, ck_step, bwd_ck, True)
    base_dos = single_dos if (single_dos is not None and single_dos.nbytes <= (32 << 20)) else None
    return ck_step, fwd_ck, bwd_ck, base_dos


def window_score_interval_edit(
    base_alleles: np.ndarray,
    v_idx: int,
    left: int,
    right: int,
    edit_codes: np.ndarray,
    win,
    samples: int,
    ck_step: int,
    fwd_ck: np.ndarray,
    bwd_ck: np.ndarray,
    base_dos: np.ndarray | None = None,
) -> np.ndarray:
    """Exact per-sample score (without normalisers) when founder ``v_idx`` is replaced on ``[left, right)``."""
    founders, sites = base_alleles.shape
    out = np.zeros(samples, np.float64)
    if samples == 0 or sites == 0:
        return out
    ro_win = _ro_win(win)
    states = founders * (founders + 1) // 2
    ck_l = left // ck_step
    lo_s = ck_l * ck_step
    ck_r = (right + ck_step - 1) // ck_step
    hi_s = min(sites, ck_r * ck_step)
    step = max(1, min(int(capacity(ro_win)), max(1, (32 << 20) // max(1, states))))
    f_rows = np.ascontiguousarray(fwd_ck[:, ck_l, :].copy(), np.float64)
    if base_dos is not None and (hi_s - lo_s) <= step:
        dos = np.ascontiguousarray(base_dos[lo_s:hi_s].copy(), np.int8)
        _patch_dosages_founder(
            frozen(base_alleles, np.int16), frozen(edit_codes, np.int16),
            int(v_idx), int(lo_s), int(left), int(right), pair_index(founders), dos,
        )
        _window_fwd_only_stretch(f_rows, dos, lo_s, hi_s, ro_win, 0, samples)
    else:
        span_alleles = np.ascontiguousarray(base_alleles[:, lo_s:hi_s].copy(), np.int16)
        span_alleles[v_idx, left - lo_s : right - lo_s] = edit_codes
        first, second = unordered_pairs(founders)
        for seg_lo in range(lo_s, hi_s, step):
            seg_hi = min(hi_s, seg_lo + step)
            dos = pair_dosages(span_alleles, first, second, seg_lo - lo_s, seg_hi - lo_s)
            _window_fwd_only_stretch(f_rows, dos, seg_lo, seg_hi, ro_win, 0, samples)
    _combine_fwd_bwd_max(f_rows, np.ascontiguousarray(bwd_ck[:, ck_r, :], np.float64), out)
    return out


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _emit_haps_row_mod(row, haps_t, site, terms, hf, founders, mod_v, mod_val):
    """Add robust log emissions of ``haps_t[site]`` (optionally overriding ``mod_v``) to ``row``."""
    all_called = True
    for a in range(founders):
        ha = haps_t[site, a]
        hf[a] = ha
        if ha < 0 and a != mod_v:
            all_called = False
    if mod_v >= 0:
        hf[mod_v] = mod_val
        if mod_val < 0:
            all_called = False
    q = 0
    if all_called:
        for a in range(founders):
            ha = hf[a]
            for b in range(a, founders):
                row[q] += terms[ha + hf[b]]
                q += 1
    else:
        for a in range(founders):
            ha = hf[a]
            for b in range(a, founders):
                row[q] += terms[pair_code7(ha, hf[b])]
                q += 1


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _prev_info_site(evidence, kept, sample, site, floor_site):
    """Largest informative site strictly below ``site`` and at least ``floor_site``, or ``floor_site - 1``."""
    p = site - 1
    while p >= floor_site and not informative_at(evidence, kept, sample, p):
        p -= 1
    return p


@kernel(overloads="f64[1]:ro, i64, i64, f64", cache=True, nogil=True)
def _gap_hazard_cost(hazards, left, right, founders_f):
    """Canonical gap switch cost (float32-rounded, promoted to float64) across ``(left, right]``.

    Delegates to ``refinement.window._hazard_sum_direct`` (left-to-right for gaps ``<= _LOCAL_PROBE``,
    dyadic ``_HAZ_LEAF`` tree above) so ``float32`` rounding matches ``_ExchangeScorer`` bitwise.
    Kept out-of-line so ``parallel=True`` callers do not duplicate ``_hazard_sum_direct``'s IR.
    """
    return np.float64(gap_cost(_hazard_sum_direct(hazards, left + 1, right + 1), founders_f))


@kernel(
    overloads=(
        "i64, i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1], f64[2], i64[1]*2, b,"
        " i64[1]*2, f64[3], i64[2]*2, i64*3, f64, i64*2"
    ),
    cache=True,
    nogil=True,
)
def _bwd_checkpoints_sample(
    s, haps_t, evidence, kept, hazards, targets, start_rows, start_sites, start_prev, use_start,
    first_info, last_info, out_rows, out_sites, out_prev, s0, sites, founders, founders_f, states, n_targets,
):
    """Record one sample's backward DP checkpoints (outlined from _bwd_checkpoints_batch)."""
    sample = s0 + s
    row = np.zeros(states, np.float64)
    has_cached_p = False
    cached_p = np.int64(-1)
    if not use_start:
        last_f = sites - 1
        while last_f >= 0 and not informative_at(evidence, kept, sample, last_f):
            last_f -= 1
        last_info[sample] = last_f
        if last_f < 0:
            first_info[sample] = sites
            for k in range(n_targets):
                out_sites[k, sample] = -2
                out_prev[k, sample] = -1
            return
        first_f = 0
        while first_f < last_f and not informative_at(evidence, kept, sample, first_f):
            first_f += 1
        first_info[sample] = first_f
        if first_f == last_f:
            for k in range(n_targets):
                out_sites[k, sample] = -2
                out_prev[k, sample] = -1
            return
        f = last_f
    else:
        first_f = first_info[sample]
        last_f = last_info[sample]
        sf = start_sites[sample]
        if last_f <= first_f or sf == -2:
            for k in range(n_targets):
                out_sites[k, sample] = -2
                out_prev[k, sample] = -1
            return
        if sf == -1:
            f = last_f
        else:
            f = sf
            for q in range(states):
                row[q] = start_rows[sample, q]
            sp = start_prev[sample]
            if sp >= first_f:
                cached_p = sp
                has_cached_p = True

    maxima = np.empty(founders, np.float64)
    terms = np.empty(7, np.float64)
    hf = np.empty(founders, np.int16)
    k = n_targets - 1
    while k >= 0 and targets[k] > f:
        out_sites[k, sample] = -1
        out_prev[k, sample] = -1
        k -= 1
    while k >= 0 and targets[k] > first_f:
        if has_cached_p:
            p = cached_p
            has_cached_p = False
        else:
            p = _prev_info_site(evidence, kept, sample, f, first_f)
        while k >= 0 and targets[k] > first_f and targets[k] > p:
            out_sites[k, sample] = f
            out_prev[k, sample] = p
            for q in range(states):
                out_rows[k, sample, q] = row[q]
            k -= 1
        if k < 0 or targets[k] <= first_f or p < first_f:
            break
        _site_terms(evidence[sample, f], terms)
        _emit_haps_row_mod(row, haps_t, f, terms, hf, founders, -1, np.int16(0))
        transition(row, _gap_hazard_cost(hazards, np.int64(p), np.int64(f), founders_f), maxima)
        f = p
    while k >= 0:
        out_sites[k, sample] = -2
        out_prev[k, sample] = -1
        k -= 1


@kernel(
    overloads=(
        "i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1], f64[2], i64[1]*2, b, "
        "i64[1]*2, f64[3], i64[2]*2, i64*2"
    ),
    parallel=True, nogil=True, cache=True,
)
def _bwd_checkpoints_batch(
    haps_t, evidence, kept, hazards, targets, start_rows, start_sites, start_prev, use_start,
    first_info, last_info, out_rows, out_sites, out_prev, s0, s1,
):
    """Record backward DP vectors immediately BEFORE emitting the smallest informative site ``>= targets[k]``.

    Sentinel values in ``out_sites[k, sample]``: ``-1`` when ``targets[k] > last_info`` (start fresh at
    ``last_info`` with zeros), ``-2`` when ``targets[k] <= first_info`` (or sample has fewer than 2 active sites).
    ``out_prev[k, sample]`` stores the cached previous informative site ``p < out_sites[k, sample]`` (``-1`` when
    ``out_sites[k, sample] < 0``) so downstream sub-blocks and chunks skip rescanning uninformative gaps.
    """
    sites, founders = haps_t.shape
    founders_f = float(founders)
    states = founders * (founders + 1) // 2
    n_targets = len(targets)
    for s in prange(s1 - s0):
        _bwd_checkpoints_sample(
            np.int64(s), haps_t, evidence, kept, hazards, targets, start_rows, start_sites, start_prev,
            np.bool_(use_start), first_info, last_info, out_rows, out_sites, out_prev,
            s0, sites, founders, founders_f, states, n_targets,
        )


@kernel(
    overloads=(
        "i64, i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1]*3, i64[2], i64[1]*2,"
        " f64[1], i64[1]*2, f64[2], i64[1]*2, f64[2], i64[1], i8[1], i64*2, f64, i64, f64[2]"
    ),
    cache=True,
    nogil=True,
)
def _price_sample_iter(
    s, haps_t, evidence, kept, hazards, cuts, offsets, trials, index, pa, pb,
    sample_base, first_info, last_info, bwd_rows, bwd_sites, bwd_prev,
    fwd_rows, fwd_site, fwd_flags, s0, founders, founders_f, states, per_sample,
):
    """Price one sample's cuts in the chunk (outlined from _price_sample_batch)."""
    sample = s0 + s
    first_f = first_info[sample]
    last_f = last_info[sample]
    if last_f <= first_f:
        return
    lo = np.searchsorted(cuts, first_f, side="right")
    hi = np.searchsorted(cuts, last_f, side="right")
    if lo >= hi:
        return

    backward = np.empty((hi - lo, states), np.float64)
    row = np.zeros(states, np.float64)
    sf = bwd_sites[sample]
    has_cached_p = False
    cached_p = np.int64(-1)
    if sf == -1:
        f = last_f
    else:
        f = sf
        for q in range(states):
            row[q] = bwd_rows[sample, q]
        sp = bwd_prev[sample]
        if sp >= first_f:
            cached_p = sp
            has_cached_p = True
    maxima = np.empty(founders, np.float64)
    terms = np.empty(7, np.float64)
    hf = np.empty(founders, np.int16)
    cut = hi - 1
    while cut >= lo:
        _site_terms(evidence[sample, f], terms)
        _emit_haps_row_mod(row, haps_t, f, terms, hf, founders, -1, np.int16(0))
        if has_cached_p:
            p = cached_p
            has_cached_p = False
        else:
            p = _prev_info_site(evidence, kept, sample, f, first_f)
        while cut >= lo and cuts[cut] > p:
            for q in range(states):
                backward[cut - lo, q] = row[q]
            cut -= 1
        if cut < lo:
            break
        transition(row, _gap_hazard_cost(hazards, np.int64(p), np.int64(f), founders_f), maxima)
        f = p

    flags = int(fwd_flags[sample])
    seen = (flags & 1) != 0
    base_set = (flags & 2) != 0
    fs = fwd_site[sample]
    if not seen:
        fs = first_f
        seen = True
    f_row = fwd_rows[sample]
    joint = np.empty(states, np.float64)
    top = np.empty((founders, 3), np.int64)
    for cut in range(lo, hi):
        cut_site = cuts[cut]
        while fs < cut_site:
            _site_terms(evidence[sample, fs], terms)
            _emit_haps_row_mod(f_row, haps_t, fs, terms, hf, founders, -1, np.int16(0))
            nxt = fs + 1
            mass = hazards[nxt]
            while not informative_at(evidence, kept, sample, nxt):
                nxt += 1
                mass += hazards[nxt]
            if nxt - fs > _LOCAL_PROBE:
                transition(f_row, _gap_hazard_cost(hazards, np.int64(fs), np.int64(nxt), founders_f), maxima)
            else:
                transition(f_row, np.float64(gap_cost(mass, founders_f)), maxima)
            fs = nxt
        left, right = offsets[cut], offsets[cut + 1]
        base_val = _price_cut_inplace(
            f_row, backward[cut - lo], index, pa, pb, trials[left:right],
            per_sample[s, left:right], joint, top,
        )
        if not base_set and np.isfinite(base_val):
            sample_base[sample] = base_val
            base_set = True
    fwd_site[sample] = fs
    fwd_flags[sample] = np.int8((1 if seen else 0) | (2 if base_set else 0))


@kernel(
    overloads=(
        "i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1]*3, i64[2], i64[1]*2, "
        "f64[1]*3, i64[1]*2, f64[2], i64[1]*2, f64[2], i64[1], i8[1], i64*2"
    ),
    parallel=True, nogil=True, cache=True,
)
def _price_sample_batch(
    haps_t, evidence, kept, hazards, cuts, offsets, trials, index, pa, pb,
    total, strongest, sample_base, first_info, last_info, bwd_rows, bwd_sites, bwd_prev,
    fwd_rows, fwd_site, fwd_flags, s0, s1,
):
    """Price one chunk of cuts using a precomputed right-boundary backward checkpoint and carried forward state."""
    founders = haps_t.shape[1]
    founders_f = float(founders)
    states = founders * (founders + 1) // 2
    n_trials = len(trials)
    n_batch = s1 - s0
    per_sample = np.zeros((n_batch, n_trials), np.float64)
    for s in prange(n_batch):
        _price_sample_iter(
            np.int64(s), haps_t, evidence, kept, hazards, cuts, offsets, trials, index, pa, pb,
            sample_base, first_info, last_info, bwd_rows, bwd_sites, bwd_prev,
            fwd_rows, fwd_site, fwd_flags, s0, founders, founders_f, states, per_sample,
        )

    # Each cell is independent. Accumulate batches and samples within each batch in sample order.
    for trial in prange(n_trials):
        acc = total[trial]
        hi_g = strongest[trial]
        for s in range(n_batch):
            gain = per_sample[s, trial]
            acc += gain
            if gain > hi_g:
                hi_g = gain
        total[trial] = acc
        strongest[trial] = hi_g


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


def _stream_chunk_cuts(founders: int, samples: int) -> int:
    """Cut chunk size jointly bounded by backward-message and per-sample gain-buffer budgets so all workers stay busy."""
    base = _pricing_chunk_cuts(founders, samples)
    workers = max(1, min(samples, get_num_threads()))
    pairs = max(1, founders * (founders - 1) // 2)
    gain_cuts = max(1, _SITE_GAIN_BATCH_BYTES // max(1, 8 * workers * pairs))
    return min(base, gain_cuts)


def _pricing_dosages(haps):
    first, second = unordered_pairs(len(haps))
    return pair_dosages(frozen(haps, np.int16), first, second, 0, haps.shape[1])


def _haps_from_dosages(dosages: np.ndarray, founders: int) -> np.ndarray:
    """Recover an equivalent site-major ``int16[L, K]`` allele table from a ``pair_code7`` dosage table."""
    sites = dosages.shape[0]
    out = np.zeros((sites, founders), dtype=np.int16)
    idx = pair_index(founders)
    for a in range(founders):
        diag = dosages[:, int(idx[a, a])]
        out[:, a] = np.where(diag == 2, 1, np.where(diag == 0, 0, -2 - a)).astype(np.int16)
        uncalled = np.flatnonzero(diag == 6)
        if len(uncalled):
            for b in range(a):
                shared = dosages[uncalled, int(idx[b, a])] == 6
                if np.any(shared):
                    # Canonicalise shared latent owner to the smallest founder index in the equivalence class.
                    out[uncalled[shared], a] = np.maximum(
                        out[uncalled[shared], a], np.int16(-2 - b)
                    )
    return out


def _stream_sample_batch(n_chunks: int, states: int, samples: int) -> int:
    """Max samples per ``_StreamedPricer`` pass keeping 1- or 2-level checkpoints and ``fwd_rows`` within
    ``_BWD_CKPT_ONE_LEVEL_BYTES`` (at least 1 sample)."""
    if samples <= 1 or n_chunks <= 0 or states <= 0:
        return max(1, samples)
    per_s_vec = 8 * states
    if (n_chunks * (per_s_vec + 16) + per_s_vec) * samples <= _BWD_CKPT_ONE_LEVEL_BYTES:
        return samples
    if n_chunks <= 4:
        slots = n_chunks
    else:
        top_stride = max(2, math.isqrt(n_chunks))
        n_top = (n_chunks + top_stride - 1) // top_stride
        slots = n_top + top_stride
    per_sample = max(1, slots * (per_s_vec + 16) + per_s_vec)
    return min(samples, max(1, _BWD_CKPT_ONE_LEVEL_BYTES // per_sample))


class _StreamedPricer:
    """Exact 1-backward-checkpointed + 1-forward cut pricer across ascending cut chunks (O(S L K^2) DP total).

    Callers with large ``S`` slice samples via :func:`_stream_sample_batch` so 1- or 2-level backward
    checkpoints plus ``fwd_rows`` stay bounded by ``_BWD_CKPT_ONE_LEVEL_BYTES``.
    """

    def __init__(self, haps_t, evidence, kept, hazards, chunk_targets, sample_base=None):
        self.haps_t = frozen(haps_t, np.int16)
        self.evidence = frozen(evidence, np.float32)
        self.kept = frozen(kept, np.bool_)
        self.hazards = frozen(hazards, np.float64)
        self.founders = int(self.haps_t.shape[1])
        self.samples = int(self.evidence.shape[0])
        self.states = self.founders * (self.founders + 1) // 2
        self.index = pair_index(self.founders)
        self.pa, self.pb = exchange_pairs(self.founders)
        self.targets = np.ascontiguousarray(chunk_targets, np.int64)
        self.n_chunks = len(self.targets)
        self.sample_base = np.zeros(self.samples, np.float64) if sample_base is None else sample_base
        self.first_info = np.empty(self.samples, np.int64)
        self.last_info = np.empty(self.samples, np.int64)
        self.fwd_rows = np.zeros((self.samples, self.states), np.float64)
        self.fwd_site = np.zeros(self.samples, np.int64)
        self.fwd_flags = np.zeros(self.samples, np.int8)
        self._cur_top = -1
        self._top_stride = 1
        self._top_rows = np.empty((0, self.samples, self.states), np.float64)
        self._top_sites = np.empty((0, self.samples), np.int64)
        self._top_prev = np.empty((0, self.samples), np.int64)
        self._sub_rows = self._top_rows
        self._sub_sites = self._top_sites
        self._sub_prev = self._top_prev
        if not self.samples or not self.n_chunks or not self.states:
            return
        per_s_vec = 8 * self.states
        one_level_bytes = (self.n_chunks * (per_s_vec + 16) + per_s_vec) * self.samples
        if self.n_chunks <= 4 or one_level_bytes <= _BWD_CKPT_ONE_LEVEL_BYTES:
            top_targets = self.targets
        else:
            self._top_stride = max(2, math.isqrt(self.n_chunks))
            n_top = (self.n_chunks + self._top_stride - 1) // self._top_stride
            top_targets = np.ascontiguousarray(
                [self.targets[min((t + 1) * self._top_stride, self.n_chunks) - 1] for t in range(n_top)],
                np.int64,
            )
            self._sub_rows = np.empty((self._top_stride, self.samples, self.states), np.float64)
            self._sub_sites = np.empty((self._top_stride, self.samples), np.int64)
            self._sub_prev = np.empty((self._top_stride, self.samples), np.int64)
        self._top_rows = np.empty((len(top_targets), self.samples, self.states), np.float64)
        self._top_sites = np.empty((len(top_targets), self.samples), np.int64)
        self._top_prev = np.empty((len(top_targets), self.samples), np.int64)
        empty_r = np.empty((0, 0), np.float64)
        empty_s = np.empty(0, np.int64)
        _bwd_checkpoints_batch(
            self.haps_t, self.evidence, self.kept, self.hazards, top_targets, empty_r, empty_s, empty_s, False,
            self.first_info, self.last_info, self._top_rows, self._top_sites, self._top_prev, 0, self.samples,
        )

    def _bwd_for(self, chunk_idx: int):
        if self._top_stride == 1:
            return self._top_rows[chunk_idx], self._top_sites[chunk_idx], self._top_prev[chunk_idx]
        top_idx = chunk_idx // self._top_stride
        if top_idx != self._cur_top:
            c0 = top_idx * self._top_stride
            c1 = min(c0 + self._top_stride, self.n_chunks)
            m = c1 - c0
            _bwd_checkpoints_batch(
                self.haps_t, self.evidence, self.kept, self.hazards,
                np.ascontiguousarray(self.targets[c0:c1], np.int64),
                self._top_rows[top_idx], self._top_sites[top_idx], self._top_prev[top_idx], True,
                self.first_info, self.last_info,
                self._sub_rows[:m], self._sub_sites[:m], self._sub_prev[:m], 0, self.samples,
            )
            self._cur_top = top_idx
        local = chunk_idx - top_idx * self._top_stride
        return self._sub_rows[local], self._sub_sites[local], self._sub_prev[local]

    def price_chunk(self, chunk_idx: int, cuts: np.ndarray, offsets: np.ndarray, trials: np.ndarray):
        total = np.zeros(len(trials), np.float64)
        if not len(trials) or not self.samples:
            return total, total.copy()
        strongest = np.full(len(trials), -np.inf, np.float64)
        cuts_c = np.ascontiguousarray(cuts, np.int64)
        offsets_c = np.ascontiguousarray(offsets, np.int64)
        trials_c = np.ascontiguousarray(trials, np.int64)
        bwd_rows, bwd_sites, bwd_prev = self._bwd_for(chunk_idx)
        batch = min(self.samples, max(1, _SITE_GAIN_BATCH_BYTES // max(1, 8 * len(trials_c))))
        for start in range(0, self.samples, batch):
            _price_sample_batch(
                self.haps_t, self.evidence, self.kept, self.hazards, cuts_c, offsets_c, trials_c,
                self.index, self.pa, self.pb, total, strongest, self.sample_base,
                self.first_info, self.last_info, bwd_rows, bwd_sites, bwd_prev,
                self.fwd_rows, self.fwd_site, self.fwd_flags, start, min(start + batch, self.samples),
            )
        return total, strongest


def _price_requests(dosages, founders, evidence, kept, hazards, cuts, offsets, trials, *, sample_base=None):
    """Score a bounded chunk of requests in cut order, with lexicographic pair indices per cut."""
    total = np.zeros(len(trials), np.float64)
    samples = len(evidence)
    if not len(trials) or not samples:
        return total, total.copy()
    k = int(founders)
    cuts_c = np.ascontiguousarray(cuts, np.int64)
    haps_t = _haps_from_dosages(np.asarray(dosages, np.int8), k)
    targets = np.array([cuts_c[-1]], np.int64)
    s_batch = _stream_sample_batch(1, k * (k + 1) // 2, samples)
    if s_batch >= samples:
        pricer = _StreamedPricer(haps_t, evidence, kept, hazards, targets, sample_base=sample_base)
        return pricer.price_chunk(0, cuts_c, offsets, trials)
    strongest = np.full(len(trials), -np.inf, np.float64)
    for s0 in range(0, samples, s_batch):
        s1 = min(s0 + s_batch, samples)
        sb = None if sample_base is None else sample_base[s0:s1]
        pricer = _StreamedPricer(haps_t, evidence[s0:s1], kept, hazards, targets, sample_base=sb)
        t_part, top_part = pricer.price_chunk(0, cuts_c, offsets, trials)
        total += t_part
        np.maximum(strongest, top_part, out=strongest)
    return total, strongest


_default_price_requests = _price_requests


def _price_all_pairs(haps, evidence, kept, hazards, physical, pairs, sample_base):
    """Price all ``pairs`` unordered distinct pairs at every ascending physical cut via 1-bwd-ckpt + 1-fwd pass."""
    n_cuts = len(physical)
    samples = len(evidence)
    out_total = np.zeros((n_cuts, pairs), np.float64)
    out_top = np.zeros_like(out_total)
    if not n_cuts or not pairs or not samples:
        return out_total, out_top
    founders = len(haps)
    chunk = _stream_chunk_cuts(founders, samples)
    targets = np.asarray(
        [physical[min(lo + chunk, n_cuts) - 1] for lo in range(0, n_cuts, chunk)], dtype=np.int64
    )
    haps_t = np.ascontiguousarray(np.asarray(haps, np.int16).T)
    pair_numbers = np.arange(pairs, dtype=np.int64)
    s_batch = _stream_sample_batch(len(targets), founders * (founders + 1) // 2, samples)
    if s_batch < samples:
        out_top.fill(-np.inf)
    for s0 in range(0, samples, s_batch):
        s1 = min(s0 + s_batch, samples)
        sb = None if sample_base is None else sample_base[s0:s1]
        ev_slice = evidence if s_batch >= samples else evidence[s0:s1]
        pricer = _StreamedPricer(haps_t, ev_slice, kept, hazards, targets, sample_base=sb)
        for c_idx, lo in enumerate(range(0, n_cuts, chunk)):
            hi = min(lo + chunk, n_cuts)
            span = hi - lo
            total, strongest = pricer.price_chunk(
                c_idx,
                physical[lo:hi],
                np.arange(span + 1, dtype=np.int64) * pairs,
                np.tile(pair_numbers, span),
            )
            if s_batch >= samples:
                out_total[lo:hi] = total.reshape(span, pairs)
                out_top[lo:hi] = strongest.reshape(span, pairs)
            else:
                out_total[lo:hi] += total.reshape(span, pairs)
                np.maximum(out_top[lo:hi], strongest.reshape(span, pairs), out=out_top[lo:hi])
    return out_total, out_top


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

    Uses one (optionally two-level) checkpointed backward pass plus one forward pass carried across chunks
    (``O(S L K^2 + S G K^3)`` total, independent of chunk count), preserving exact sample addition order
    and sizing chunks jointly with ``_SITE_GAIN_BATCH_BYTES`` so every active worker stays saturated.
    """
    founders = len(haps)
    pairs = founders * (founders - 1) // 2
    objective = np.flatnonzero(kept)
    sample_base = np.zeros(len(evidence), np.float64) if base_out is not None else None
    if cuts is None and stride is not None:
        grid = objective[:: int(stride)]
        result = np.zeros((len(grid), pairs), np.float64)
        top = np.zeros_like(result)
        if len(grid) > 1 and pairs:
            physical = np.ascontiguousarray(grid[1:], dtype=np.int64)
            result[1:], top[1:] = _price_all_pairs(haps, evidence, kept, hazards, physical, pairs, sample_base)
        if base_out is not None and sample_base is not None:
            base_out.append(float(sample_base.sum()))
        return result, top

    grid_obj = (
        site_exchange_coarse_grid(kept, hazards, reset_rate=reset_rate)
        if cuts is None
        else np.asarray(cuts, dtype=np.int64)
    )
    if not len(grid_obj) or not pairs:
        if base_out is not None:
            base_out.append(0.0)
        return np.zeros((len(grid_obj), pairs), np.float64), np.zeros((len(grid_obj), pairs), np.float64)
    physical = np.ascontiguousarray(objective[grid_obj], dtype=np.int64)
    result, top = _price_all_pairs(haps, evidence, kept, hazards, physical, pairs, sample_base)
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


@kernel(overloads="i16[2]:ro, f32[2]:ro, i16[2]:ro, f32[2]:ro, i64, i64", parallel=True, nogil=True, cache=True)
def _posterior_locked_partners_kernel(states, state_prob, alt_states, alt_prob, founders, chunks):
    """int16 (K, L): founder ``u`` locked to ``v`` via posterior partner purity >= 0.85 (D05-18)."""
    samples, sites = states.shape
    first, second = unordered_pairs(founders)
    partner = np.full((founders, sites), -1, np.int16)
    for chunk in prange(chunks):
        use_mass = np.zeros(founders, np.float64)
        pair_mass = np.zeros((founders, founders), np.float64)
        for f in range(sites * chunk // chunks, sites * (chunk + 1) // chunks):
            for v in range(founders):
                use_mass[v] = 0.0
                for u in range(founders):
                    pair_mass[v, u] = 0.0
            for s in range(samples):
                z1 = states[s, f]
                q1 = np.float64(state_prob[s, f]) if z1 >= 0 else 0.0
                if z1 >= 0 and q1 > 0.0:
                    a, b = first[z1], second[z1]
                    use_mass[a] += q1
                    pair_mass[a, b] += q1
                    if b != a:
                        use_mass[b] += q1
                        pair_mass[b, a] += q1
                z2 = alt_states[s, f]
                q2 = np.float64(alt_prob[s, f]) if z2 >= 0 else 0.0
                if z2 >= 0 and q2 > 0.0:
                    a, b = first[z2], second[z2]
                    use_mass[a] += q2
                    pair_mass[a, b] += q2
                    if b != a:
                        use_mass[b] += q2
                        pair_mass[b, a] += q2
            for v in range(founders):
                um = use_mass[v]
                if um < _POSTERIOR_LOCK_MIN_USE:
                    continue
                best_u = -1
                best_m = -1.0
                for u in range(founders):
                    if u != v:
                        mv = pair_mass[v, u]
                        if mv > best_m:
                            best_m = mv
                            best_u = u
                if best_u >= 0 and best_m >= _POSTERIOR_LOCK_PURITY * um:
                    partner[v, f] = np.int16(best_u)
    return partner


def posterior_locked_partners(states, state_prob, alt_states, alt_prob, founders, chunks):
    """int16 (K, L): founder ``u`` locked to ``v`` via posterior partner purity >= 0.85 (D05-18).

    Aggregates both top-1 and top-2 forward-backward posterior pair probabilities per sample so a
    ±eps Viterbi tie flip in one uncertain sample cannot shatter a locked run. Because purity > 0.50,
    any locked partner ``u`` is mathematically unique with zero tie-breaking needed.
    """
    return _posterior_locked_partners_kernel(
        frozen(states, np.int16),
        frozen(state_prob, np.float32),
        frozen(alt_states, np.int16),
        frozen(alt_prob, np.float32),
        int(founders),
        int(chunks),
    )


posterior_locked_partners.kernel_declaration = _posterior_locked_partners_kernel.kernel_declaration  # type: ignore[attr-defined]
posterior_locked_partners.overloads = _posterior_locked_partners_kernel.overloads  # type: ignore[attr-defined]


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


@kernel(overloads="i16[2]:ro, i64*3, i64[1]*2", cache=True, nogil=True)
def _run_carriers_numba(states, v, left, right, first, second):
    """int64 array of sample rows using founder ``v`` anywhere on ``[left, right)`` (zero transient matrix)."""
    samples = states.shape[0]
    out = np.empty(samples, np.int64)
    n = 0
    for s in range(samples):
        for f in range(left, right):
            z = states[s, f]
            if z >= 0 and (first[z] == v or second[z] == v):
                out[n] = s
                n += 1
                break
    return out[:n]


@kernel(overloads="i16[2]:ro, i64*2, i64[1], i64*3, i64[1]*2", cache=True, nogil=True)
def _extended_bounds_numba(states, v, u, carriers, left, right, max_ext, first, second):
    """Streaming outward scan from ``[left, right)`` capped at ``max_ext`` sites per side (``-1`` = unlimited)."""
    sites = states.shape[1]
    n_car = len(carriers)
    stop_lim = sites if max_ext < 0 or right + max_ext > sites else right + max_ext
    stop = right
    while stop < stop_lim:
        used = False
        ok = True
        for ci in range(n_car):
            z = states[carriers[ci], stop]
            if z >= 0:
                a = first[z]
                b = second[z]
                if a == v:
                    used = True
                    if b != u:
                        ok = False
                        break
                elif b == v:
                    used = True
                    if a != u:
                        ok = False
                        break
        if not used or not ok:
            break
        stop += 1
    start_lim = 0 if max_ext < 0 or left - max_ext < 0 else left - max_ext
    start = left
    while start > start_lim:
        f = start - 1
        used = False
        ok = True
        for ci in range(n_car):
            z = states[carriers[ci], f]
            if z >= 0:
                a = first[z]
                b = second[z]
                if a == v:
                    used = True
                    if b != u:
                        ok = False
                        break
                elif b == v:
                    used = True
                    if a != u:
                        ok = False
                        break
        if not used or not ok:
            break
        start = f
    return start, stop


def _extended_bounds(
    states: np.ndarray, v: int, u: int, carriers: np.ndarray, left: int, right: int, first, second,
    *, max_ext: int = -1,
) -> tuple[int, int]:
    """[start, stop): the maximal site interval containing the strict run [left, right) on which some carrier uses v
    and every carrier that uses v is in the state {u, v}, bounded to ``max_ext`` sites per side when ``>= 0``."""
    return tuple(int(x) for x in _extended_bounds_numba(
        frozen(states, np.int16), int(v), int(u), np.ascontiguousarray(carriers, np.int64),
        int(left), int(right), int(max_ext), np.ascontiguousarray(first, np.int64), np.ascontiguousarray(second, np.int64),
    ))


def _candidates_impl(
    states: np.ndarray, partner: np.ndarray, *, max_ext_mult: int | None = None
) -> list[dict[str, Any]]:
    """Shared candidate generator; when ``max_ext_mult`` is set, bounds extension probes symmetrically to O(K S L)."""
    founders, sites = partner.shape
    if founders == 0 or sites == 0:
        return []
    first, second = pair_tables(founders)
    states_ro = frozen(states, np.int16)
    found = []
    offered: set[tuple[int, int, int, int, int]] = set()
    ext_cache: dict[tuple[int, int, tuple[int, ...]], tuple[int, int]] = {}
    for v in range(founders):
        row = partner[v]
        bounds = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, sites]
        strict_runs = []
        for left, right in zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
            u = int(row[left])
            if u < 0:
                continue
            car_arr = _run_carriers_numba(states_ro, v, int(left), int(right), first, second)
            strict_runs.append((int(left), int(right), u, car_arr, car_arr.tolist()))
        n_strict = len(strict_runs)
        use_cap = max_ext_mult is not None and n_strict > max_ext_mult
        base_ext = max(1, (int(max_ext_mult) * sites) // n_strict) if use_cap and max_ext_mult is not None else -1
        for left, right, u, car_arr, carriers in strict_runs:
            anchors = _run_anchors(states_ro, v, left, left - 1, first, second)
            anchors |= _run_anchors(states_ro, v, right - 1, right, first, second)
            for w in sorted(anchors - {u, v}):
                offered.add((v, u, int(w), left, right))
                found.append(dict(v=v, u=u, w=int(w), start=left, stop=right, carriers=carriers, extended=False))
            if use_cap:
                max_ext = max(right - left, base_ext)
                start, stop = _extended_bounds(states_ro, v, u, car_arr, left, right, first, second, max_ext=max_ext)
            else:
                ext_key = (v, u, tuple(carriers))
                cached_ext = ext_cache.get(ext_key)
                if cached_ext is not None and left < cached_ext[1]:
                    start, stop = cached_ext
                else:
                    start, stop = _extended_bounds(states_ro, v, u, car_arr, left, right, first, second)
                    ext_cache[ext_key] = (start, stop)
            if (start, stop) == (left, right):
                continue
            anchors |= _run_anchors(states_ro, v, start, start - 1, first, second)
            anchors |= _run_anchors(states_ro, v, stop - 1, stop, first, second)
            for w in sorted(anchors - {u, v}):
                key = (v, u, int(w), start, stop)
                if key in offered:
                    continue
                offered.add(key)
                found.append(dict(v=v, u=u, w=int(w), start=start, stop=stop, carriers=carriers, extended=True))
    found.sort(key=lambda candidate: (candidate["v"], candidate["start"], candidate["stop"], candidate["w"]))
    return found


def candidates(states: np.ndarray, partner: np.ndarray) -> list[dict[str, Any]]:
    """Locked runs with an anchor, strict and extended: dicts v, u, w, start, stop (component sites, half-open),
    carriers (sample rows), extended (bool).

    states: paint's int16 (S, L); partner: locked_partners' int16 (K, L). A strict run is a maximal run of sites
    where partner[v] = u >= 0; its carriers are every sample whose path uses v at some site of it. Its extended run
    is the maximal interval containing it on which some carrier uses v and every carrier using v is in the state
    {u, v} (samples outside the carriers are not read); it is offered, with the same carriers, when it is longer
    than the strict run. One candidate per distinct anchor w: a founder (not u, not v) that a sample using v at an
    end of the run pairs with v at the neighbouring site outside it; an extended run also keeps its strict run's
    anchors. A candidate equal to an earlier one on (v, u, w, start, stop) is dropped. Outward extension probes
    are symmetrically capped by ``EXCHANGE_MAX_SITES_PER_FOUNDER`` (matching ``exchange_pass``) so direct calls
    remain ``O(K S L)`` even with many strict runs. Painted states only, no allele. Order: v, start, stop, w
    ascending."""
    return _candidates_impl(states, partner, max_ext_mult=int(_EXCHANGE_MAX_SITES_PER_FOUNDER))


_default_candidates = candidates


def _run_anchors_posterior(
    states: np.ndarray,
    state_prob: np.ndarray,
    alt_states: np.ndarray,
    alt_prob: np.ndarray,
    v: int,
    inside: int,
    outside: int,
    first: np.ndarray,
    second: np.ndarray,
) -> set[int]:
    """Founders paired with ``v`` at ``outside`` by samples carrying ``v`` at ``inside`` (top-1 & top-2 posterior, D05-18)."""
    if outside < 0 or outside >= states.shape[1]:
        return set()
    p_min = _POSTERIOR_MEMBER_MIN_PROB
    s1_in = states[:, inside]
    p1_in = state_prob[:, inside]
    s2_in = alt_states[:, inside]
    p2_in = alt_prob[:, inside]
    u1 = (s1_in >= 0) & (p1_in >= p_min) & ((first[np.maximum(s1_in, 0)] == v) | (second[np.maximum(s1_in, 0)] == v))
    u2 = (s2_in >= 0) & (p2_in >= p_min) & ((first[np.maximum(s2_in, 0)] == v) | (second[np.maximum(s2_in, 0)] == v))
    users = u1 | u2
    if not np.any(users):
        return set()
    out: set[int] = set()
    for arr_s, arr_p in ((states[users, outside], state_prob[users, outside]), (alt_states[users, outside], alt_prob[users, outside])):
        ok = (arr_s >= 0) & (arr_p >= p_min)
        if np.any(ok):
            z = arr_s[ok]
            a, b = first[z], second[z]
            out.update(np.where(a == v, b, a)[(a == v) | (b == v)].tolist())
    return out


@kernel(overloads="i16[2]:ro, f32[2]:ro, i16[2]:ro, f32[2]:ro, i64*3, i64[1]*2", cache=True, nogil=True)
def _run_carriers_posterior_numba(states, state_prob, alt_states, alt_prob, v, left, right, first, second):
    """int64 sample rows carrying founder ``v`` with posterior >= 0.25 anywhere on ``[left, right)`` (D05-18)."""
    samples = states.shape[0]
    out = np.empty(samples, np.int64)
    n = 0
    for s in range(samples):
        hit = False
        for f in range(left, right):
            z1 = states[s, f]
            if z1 >= 0 and state_prob[s, f] >= _POSTERIOR_MEMBER_MIN_PROB and (first[z1] == v or second[z1] == v):
                hit = True
                break
            z2 = alt_states[s, f]
            if z2 >= 0 and alt_prob[s, f] >= _POSTERIOR_MEMBER_MIN_PROB and (first[z2] == v or second[z2] == v):
                hit = True
                break
        if hit:
            out[n] = s
            n += 1
    return out[:n]


@kernel(overloads="i16[2]:ro, f32[2]:ro, i16[2]:ro, f32[2]:ro, i64*2, i64[1], i64*3, i64[1]*2", cache=True, nogil=True)
def _extended_bounds_posterior_numba(
    states, state_prob, alt_states, alt_prob, v, u, carriers, left, right, max_ext, first, second
):
    """Posterior-weighted outward scan from ``[left, right)`` matching ``posterior_locked_partners`` purity (D05-18)."""
    sites = states.shape[1]
    n_car = len(carriers)
    stop_lim = sites if max_ext < 0 or right + max_ext > sites else right + max_ext
    stop = right
    while stop < stop_lim:
        car_use = 0.0
        car_uv = 0.0
        for ci in range(n_car):
            s = carriers[ci]
            z1 = states[s, stop]
            q1 = np.float64(state_prob[s, stop]) if z1 >= 0 else 0.0
            if z1 >= 0 and q1 > 0.0:
                a, b = first[z1], second[z1]
                if a == v or b == v:
                    car_use += q1
                    if (a == v and b == u) or (b == v and a == u):
                        car_uv += q1
            z2 = alt_states[s, stop]
            q2 = np.float64(alt_prob[s, stop]) if z2 >= 0 else 0.0
            if z2 >= 0 and q2 > 0.0:
                a, b = first[z2], second[z2]
                if a == v or b == v:
                    car_use += q2
                    if (a == v and b == u) or (b == v and a == u):
                        car_uv += q2
        if car_use < _POSTERIOR_LOCK_MIN_USE or car_uv < _POSTERIOR_LOCK_PURITY * car_use:
            break
        stop += 1
    start_lim = 0 if max_ext < 0 or left - max_ext < 0 else left - max_ext
    start = left
    while start > start_lim:
        f = start - 1
        car_use = 0.0
        car_uv = 0.0
        for ci in range(n_car):
            s = carriers[ci]
            z1 = states[s, f]
            q1 = np.float64(state_prob[s, f]) if z1 >= 0 else 0.0
            if z1 >= 0 and q1 > 0.0:
                a, b = first[z1], second[z1]
                if a == v or b == v:
                    car_use += q1
                    if (a == v and b == u) or (b == v and a == u):
                        car_uv += q1
            z2 = alt_states[s, f]
            q2 = np.float64(alt_prob[s, f]) if z2 >= 0 else 0.0
            if z2 >= 0 and q2 > 0.0:
                a, b = first[z2], second[z2]
                if a == v or b == v:
                    car_use += q2
                    if (a == v and b == u) or (b == v and a == u):
                        car_uv += q2
        if car_use < _POSTERIOR_LOCK_MIN_USE or car_uv < _POSTERIOR_LOCK_PURITY * car_use:
            break
        start = f
    return start, stop


def _candidates_posterior_impl(
    states: np.ndarray,
    state_prob: np.ndarray,
    alt_states: np.ndarray,
    alt_prob: np.ndarray,
    partner: np.ndarray,
    *,
    max_ext_mult: int | None = None,
) -> list[dict[str, Any]]:
    """Posterior-weighted candidate generator mirroring ``_candidates_impl`` without Viterbi tie cliffs (D05-18)."""
    founders, sites = partner.shape
    if founders == 0 or sites == 0:
        return []
    first, second = pair_tables(founders)
    states_ro = frozen(states, np.int16)
    p1_ro = frozen(state_prob, np.float32)
    alt_ro = frozen(alt_states, np.int16)
    p2_ro = frozen(alt_prob, np.float32)
    found = []
    offered: set[tuple[int, int, int, int, int]] = set()
    ext_cache: dict[tuple[int, int, tuple[int, ...]], tuple[int, int]] = {}
    for v in range(founders):
        row = partner[v]
        bounds = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, sites]
        strict_runs = []
        for left, right in zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
            u = int(row[left])
            if u < 0:
                continue
            car_arr = _run_carriers_posterior_numba(states_ro, p1_ro, alt_ro, p2_ro, v, int(left), int(right), first, second)
            strict_runs.append((int(left), int(right), u, car_arr, car_arr.tolist()))
        n_strict = len(strict_runs)
        use_cap = max_ext_mult is not None and n_strict > max_ext_mult
        base_ext = max(1, (int(max_ext_mult) * sites) // n_strict) if use_cap and max_ext_mult is not None else -1
        for left, right, u, car_arr, carriers in strict_runs:
            anchors = _run_anchors_posterior(states_ro, p1_ro, alt_ro, p2_ro, v, left, left - 1, first, second)
            anchors |= _run_anchors_posterior(states_ro, p1_ro, alt_ro, p2_ro, v, right - 1, right, first, second)
            for w in sorted(anchors - {u, v}):
                offered.add((v, u, int(w), left, right))
                found.append(dict(v=v, u=u, w=int(w), start=left, stop=right, carriers=carriers, extended=False))
            if use_cap:
                max_ext = max(right - left, base_ext)
                start, stop = (
                    int(x)
                    for x in _extended_bounds_posterior_numba(
                        states_ro, p1_ro, alt_ro, p2_ro, int(v), int(u), car_arr, int(left), int(right), int(max_ext), first, second
                    )
                )
            else:
                ext_key = (v, u, tuple(carriers))
                cached_ext = ext_cache.get(ext_key)
                if cached_ext is not None and left < cached_ext[1]:
                    start, stop = cached_ext
                else:
                    start, stop = (
                        int(x)
                        for x in _extended_bounds_posterior_numba(
                            states_ro, p1_ro, alt_ro, p2_ro, int(v), int(u), car_arr, int(left), int(right), -1, first, second
                        )
                    )
                    ext_cache[ext_key] = (start, stop)
            if (start, stop) == (left, right):
                continue
            anchors |= _run_anchors_posterior(states_ro, p1_ro, alt_ro, p2_ro, v, start, start - 1, first, second)
            anchors |= _run_anchors_posterior(states_ro, p1_ro, alt_ro, p2_ro, v, stop - 1, stop, first, second)
            for w in sorted(anchors - {u, v}):
                key = (v, u, int(w), start, stop)
                if key in offered:
                    continue
                offered.add(key)
                found.append(dict(v=v, u=u, w=int(w), start=start, stop=stop, carriers=carriers, extended=True))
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


@kernel(overloads="i8[1], i8[2], i64*2, b[1]:ro", cache=True, nogil=True)
def _is_copy_numba(x, haps_called, left, right, kept):
    """Zero-allocation early-exit copy predicate over ``[left, right)``."""
    founders = haps_called.shape[0]
    for k in range(founders):
        compatible = True
        for f in range(left, right):
            if kept[f]:
                xv = x[f - left]
                if xv >= 0:
                    hv = haps_called[k, f]
                    if hv >= 0 and hv != xv:
                        compatible = False
                        break
        if compatible:
            return True
    return False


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


def _append_exchange_rows(
    panel: PreparedPanel,
    identity: np.ndarray | None,
    pending: Sequence[tuple[int, int, int, np.ndarray, np.ndarray]],
) -> tuple[PreparedPanel, np.ndarray]:
    """Append ``len(pending)`` exchange rows to one block in a single ``O((R + m) L)`` allocation per field."""
    base_rows = panel.rows
    total_rows = base_rows + len(pending)
    sites = panel.sites
    if total_rows > LEAF_ROW_CAPACITY:
        raise InvariantError("a block cannot hold more prepared rows than the int16 code of uncalled alleles")
    rel_src = np.asarray(panel.released)
    inf_src = np.asarray(panel.inference)
    alt_src = np.asarray(panel.alt_probability)
    sup_src = np.asarray(panel.support)
    released = np.empty((total_rows, sites), dtype=rel_src.dtype)
    inference = np.empty((total_rows, sites), dtype=inf_src.dtype)
    alt_prob = np.empty((total_rows, sites), dtype=np.result_type(alt_src.dtype, np.float64))
    support = np.empty((total_rows, sites), dtype=np.result_type(sup_src.dtype, np.float64))
    new_id = np.empty((total_rows, sites), dtype=np.int16)
    released[:base_rows] = rel_src
    inference[:base_rows] = inf_src
    alt_prob[:base_rows] = alt_src
    support[:base_rows] = sup_src
    if identity is None:
        new_id[:base_rows] = np.arange(base_rows, dtype=np.int16)[:, None]
    else:
        new_id[:base_rows] = np.asarray(identity, dtype=np.int16)
    for offset, (source, start, stop, alleles, rel_alleles) in enumerate(pending):
        al = np.asarray(alleles, np.int8)
        rl = np.asarray(rel_alleles, np.int8)
        if (
            al.shape != (stop - start,) or rl.shape != al.shape
            or not 0 <= start < stop <= sites or not 0 <= source < base_rows
        ):
            raise ValueError("exchange row needs a source row and the read and released alleles of its site range")
        dst = base_rows + offset
        released[dst] = rel_src[source]
        released[dst, start:stop] = rl
        inference[dst] = inf_src[source]
        inference[dst, start:stop] = al
        alt_prob[dst] = alt_src[source]
        alt_prob[dst, start:stop] = np.where(al >= 0, al, 0.5).astype(np.float64)
        support[dst] = sup_src[source]
        support[dst, start:stop] = 0.0
        new_id[dst] = new_id[source]
        new_id[dst, start:stop] = dst
    return (
        replace(panel, released=released, inference=inference, alt_probability=alt_prob, support=support),
        new_id,
    )


def _batches(
    trials: list[tuple],
    panels: Sequence[PreparedPanel],
    capacity: int,
    max_bytes: int = _EXCHANGE_TRIAL_BATCH_BYTES,
) -> list[list[tuple]]:
    """The round's candidates in consecutive batches fitting ``capacity`` rows/block and ``max_bytes``."""
    batches: list[list[tuple]] = []
    current: list[tuple] = []
    load: dict[int, int] = {}
    used_bytes = 0
    bytes_per_cell = 20  # released(1) + inference(1) + alt_probability(8) + support(8) + identity(2)
    for trial in trials:
        blocks = [entry[0] for entry in trial[1]]
        if any(panels[block].rows + 1 > capacity for block in blocks):
            raise InvariantError("a block cannot hold more prepared rows than the int16 code of uncalled alleles")
        added_bytes = 0
        for block in blocks:
            sites = panels[block].sites
            if block not in load:
                added_bytes += panels[block].rows * sites * bytes_per_cell
            added_bytes += sites * bytes_per_cell
        if current and (
            any(panels[block].rows + load.get(block, 0) + 1 > capacity for block in blocks)
            or (max_bytes > 0 and used_bytes + added_bytes > max_bytes)
        ):
            batches.append(current)
            current, load, used_bytes = [], {}, 0
            added_bytes = sum((panels[block].rows + 1) * panels[block].sites * bytes_per_cell for block in blocks)
        current.append(trial)
        used_bytes += added_bytes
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


def _row_swap_mirror_digest(row: np.ndarray) -> bytes:
    """0/1 REF/ALT-swap- and mirror-invariant SHA-256 digest of one 1-D int8 allele row."""
    arr = np.ascontiguousarray(row, dtype=np.int8)
    flip = np.where(arr >= 0, np.int8(1) - arr, arr).astype(np.int8)
    d0 = _row_mirror_digest(arr)
    d1 = _row_mirror_digest(flip)
    return d0 if d0 <= d1 else d1


def _exchange_orbit(haps, kept, candidate) -> bytes:
    """A joint key for v, u and w, which together determine the proposed exchange row.

    Transform the three roles together. Transforming w alone can change the trial.
    """
    lo, hi = candidate["start"], candidate["stop"]
    rows = haps[[candidate["v"], candidate["u"], candidate["w"]], lo:hi][:, kept[lo:hi]]
    flip = np.where(rows >= 0, np.int8(1) - rows, rows)
    key = min(rows.tobytes(), rows[:, ::-1].tobytes(), flip.tobytes(), flip[:, ::-1].tobytes())
    return hashlib.sha256(key).digest()


def _exchange_round_cap(founders: int) -> int:
    """``O(log K)`` sequential-round backstop for ``exchange_pass`` and ``site_exchange_pass``."""
    return int(_EXCHANGE_MAX_ROUNDS_BASE) + int(_EXCHANGE_MAX_ROUNDS_LOG_FACTOR) * max(
        1, (max(2, int(founders)) - 1).bit_length()
    )


def _cap_exchange_candidates(
    found: list[dict[str, Any]],
    states: np.ndarray,
    haps_called: np.ndarray,
    kept: np.ndarray,
    founders: int,
) -> tuple[list[dict[str, Any]], int]:
    """Bound anchors per locked run and total candidate-site span per founder with exact symmetry.

    Preserves all candidates whenever every run has at most ``_EXCHANGE_MAX_ANCHORS_PER_RUN`` anchors and
    every founder's total candidate span is at most ``_EXCHANGE_MAX_SITES_PER_FOUNDER * L``. When a cap fires,
    ranking and tie-breaking are strictly invariant under 0/1 swap, founder permutation, and chromosome mirror.
    """
    max_anchors = int(_EXCHANGE_MAX_ANCHORS_PER_RUN)
    max_mult = int(_EXCHANGE_MAX_SITES_PER_FOUNDER)
    sites = int(haps_called.shape[1])
    if len(found) <= min(max_anchors, max_mult):
        return found, 0
    by_run: dict[tuple[int, int, int, int, bool], list[dict[str, Any]]] = {}
    for cand in found:
        rkey = (
            int(cand["v"]), int(cand["u"]), int(cand["start"]), int(cand["stop"]),
            bool(cand.get("extended", False)),
        )
        by_run.setdefault(rkey, []).append(cand)
    first = second = None
    kept_mask = np.asarray(kept, dtype=np.bool_)
    after_anchor: list[dict[str, Any]] = []
    dropped = 0
    for (v, _, start, stop, _), group in by_run.items():
        if len(group) <= max_anchors:
            after_anchor.extend(group)
            continue
        if first is None:
            first, second = pair_tables(founders)
        # Anchor support counts only outer boundaries (start - 1, stop), not interior boundaries of extended runs.
        counts: dict[int, int] = {}
        for inside, outside in ((start, start - 1), (stop - 1, stop)):
            if 0 <= outside < sites:
                at_end = states[:, inside]
                users = (at_end >= 0) & ((first[at_end] == v) | (second[at_end] == v))
                beyond = states[users, outside]
                beyond = beyond[beyond >= 0]
                a, b = first[beyond], second[beyond]
                other = np.where(a == v, b, a)[(a == v) | (b == v)]
                for w_val in other.tolist():
                    counts[w_val] = counts.get(w_val, 0) + 1
        buckets: dict[int, list[dict[str, Any]]] = {}
        for cand in group:
            buckets.setdefault(-counts.get(int(cand["w"]), 0), []).append(cand)
        chosen_g: list[dict[str, Any]] = []
        for neg_cnt in sorted(buckets):
            bucket = buckets[neg_cnt]
            need = max_anchors - len(chosen_g)
            if len(bucket) <= need:
                chosen_g.extend(bucket)
            else:
                sub_k = kept_mask[start:stop]

                def anchor_key(c):
                    return (
                        _row_swap_mirror_digest(haps_called[int(c["w"]), start:stop][sub_k]),
                        _exchange_orbit(haps_called, kept_mask, c),
                    )

                # Never let numeric founder enumeration split a residual orbit.
                ranked = sorted(((anchor_key(c), c) for c in bucket), key=lambda item: item[0])
                for _, tied in itertools.groupby(ranked, key=lambda item: item[0]):
                    group_members = [item[1] for item in tied]
                    if len(group_members) > need:
                        break
                    chosen_g.extend(group_members)
                    need -= len(group_members)
                break
        dropped += len(group) - len(chosen_g)
        after_anchor.extend(chosen_g)

    budget_v = max_mult * sites
    by_v: dict[int, list[dict[str, Any]]] = {}
    for cand in after_anchor:
        by_v.setdefault(int(cand["v"]), []).append(cand)
    final: list[dict[str, Any]] = []
    kept_prefix: np.ndarray | None = None
    n_kept = 0
    for group in by_v.values():
        if sum(int(c["stop"]) - int(c["start"]) for c in group) <= budget_v:
            final.extend(group)
            continue
        vbuckets: dict[tuple[int, int, int, int], list[dict[str, Any]]] = {}
        for cand in group:
            s0, s1 = int(cand["start"]), int(cand["stop"])
            pkey = (0 if not cand.get("extended", False) else 1, -len(cand["carriers"]), -(s1 - s0), abs((s0 + s1) - sites))
            vbuckets.setdefault(pkey, []).append(cand)
        used = 0
        kept_v = 0
        for pkey in sorted(vbuckets):
            bucket = vbuckets[pkey]
            b_span = sum(int(c["stop"]) - int(c["start"]) for c in bucket)
            if used + b_span <= budget_v:
                final.extend(bucket)
                used += b_span
                kept_v += len(bucket)
                continue
            if kept_prefix is None:
                kept_prefix = np.concatenate([[0], np.cumsum(kept_mask, dtype=np.int64)])
                n_kept = int(kept_prefix[-1])

            def _span_tie_key(c: dict[str, Any]) -> tuple[bytes, bytes, bytes, int, int, bytes]:
                s0, s1 = int(c["start"]), int(c["stop"])
                v_i, u_i, w_i = int(c["v"]), int(c["u"]), int(c["w"])
                sub_k = kept_mask[s0:s1]
                k0, k1 = int(kept_prefix[s0]), int(kept_prefix[s1])  # type: ignore[index]
                x_row = _make_exchange_row(haps_called, kept_mask, v_i, u_i, w_i, s0, s1)
                return (
                    _row_swap_mirror_digest(haps_called[w_i, s0:s1][sub_k]),
                    _row_swap_mirror_digest(haps_called[u_i, s0:s1][sub_k]),
                    _row_swap_mirror_digest(x_row[sub_k]),
                    abs((k0 + k1) - n_kept),
                    -(k1 - k0),
                    _exchange_orbit(haps_called, kept_mask, c),
                )

            ordered = sorted(((_span_tie_key(c), c) for c in bucket), key=lambda item: item[0])
            for _, tied in itertools.groupby(ordered, key=lambda item: item[0]):
                group_members = [item[1] for item in tied]
                span = sum(int(c["stop"]) - int(c["start"]) for c in group_members)
                if used + span <= budget_v:
                    final.extend(group_members)
                    used += span
                    kept_v += len(group_members)
        dropped += len(group) - kept_v
    if dropped == 0:
        return found, 0
    final.sort(key=lambda c: (c["v"], c["start"], c["stop"], c["w"]))
    return final, dropped


def _is_exact_site_engine(engine: Any) -> bool:
    """True when ``engine`` is the stage's exact fixed-K site-Viterbi scorer (``_ExchangeScorer``)."""
    return (
        callable(getattr(engine, "_normalisers", None))
        and hasattr(engine, "_windows")
        and hasattr(engine, "_leaves")
    )


def _make_exchange_row(haps_called: np.ndarray, kept: np.ndarray, v: int, u: int, w: int, left: int, right: int) -> np.ndarray:
    """Build the ``int8[right - left]`` exchange row on ``[left, right)`` using read alleles."""
    rv = haps_called[v, left:right]
    return np.where(kept[left:right], exchange_row(rv, haps_called[u, left:right], haps_called[w, left:right]), rv).astype(
        np.int8
    )


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _exchange_allele_code(haps_t, site, v, u, w):
    """Coded allele of exchange row ``(v, u, w)`` at one kept site (0, 1, or ``_PRIVATE_UNCALLED``)."""
    hv = haps_t[site, v]
    hu = haps_t[site, u]
    if hv >= 0 and hu >= 0:
        if hu == hv:
            return hv
        hw = haps_t[site, w]
        if hw >= 0:
            return np.int16(1 - hw)
    return _PRIVATE_UNCALLED


@kernel(
    overloads=(
        "i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64*3, f64[2], i64[1]*3, f64[2], f64[1]*3, i16[1]"
    ),
    cache=True,
    nogil=True,
)
def _fill_sample_bwd_ckpts(
    haps_t, evidence, kept, hazards, sample, step, n_ck,
    ckpt_rows, ckpt_site, ckpt_prev, ckpt_gap_id, gap_rows,
    row, maxima, terms, hf,
):
    """Fill stride-``step`` backward DP checkpoints, cached gap rows, and exact base score for one sample.

    For every informative gap ``(p, f]`` with ``f - p > step`` referenced by at least one checkpoint (or by
    ``last_f``, recorded in unused slot ``0``), stores the emitted-and-transitioned backward vector in
    ``gap_rows[gid]`` so short- and long-job boundary scans skip rescanning long uninformative gaps bitwise.
    """
    sites, founders = haps_t.shape
    founders_f = float(founders)
    states = founders * (founders + 1) // 2
    last_f = sites - 1
    while last_f >= 0 and not informative_at(evidence, kept, sample, last_f):
        last_f -= 1
    if last_f < 0:
        return np.int64(sites), np.int64(-1), 0.0
    first_f = 0
    while first_f < last_f and not informative_at(evidence, kept, sample, first_f):
        first_f += 1
    ckpt_site[0] = -2
    ckpt_prev[0] = -1
    ckpt_gap_id[0] = -1
    for q in range(states):
        row[q] = 0.0
    ck = n_ck - 1
    while ck >= 1 and ck * step > last_f:
        ckpt_site[ck] = -1
        ckpt_prev[ck] = -1
        ckpt_gap_id[ck] = -1
        ck -= 1
    f = last_f
    n_gaps = np.int64(0)
    base_raw = 0.0
    while True:
        p = _prev_info_site(evidence, kept, sample, f, first_f) if f > first_f else first_f - 1
        is_last = f == last_f
        gid = np.int64(-1)
        if p >= first_f and (f - p > step) and (is_last or (ck >= 1 and ck * step > p)):
            gid = n_gaps
            n_gaps += 1
        if is_last:
            ckpt_prev[0] = p
            ckpt_gap_id[0] = gid
        while ck >= 1 and ck * step > p:
            ckpt_site[ck] = f
            ckpt_prev[ck] = p
            ckpt_gap_id[ck] = gid
            for q in range(states):
                ckpt_rows[ck, q] = row[q]
            ck -= 1
        _site_terms(evidence[sample, f], terms)
        _emit_haps_row_mod(row, haps_t, f, terms, hf, founders, -1, np.int16(0))
        if p < first_f:
            base_raw = row_max(row)
            break
        transition(row, _gap_hazard_cost(hazards, np.int64(p), np.int64(f), founders_f), maxima)
        if gid >= 0:
            for q in range(states):
                gap_rows[gid, q] = row[q]
        f = p
    while ck >= 1:
        ckpt_site[ck] = -2
        ckpt_prev[ck] = -1
        ckpt_gap_id[ck] = -1
        ck -= 1
    return np.int64(first_f), np.int64(last_f), base_raw


@kernel(
    overloads="i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64*4, i64[1]*2, f64[1], f64[3], i64[2]*3, f64[3]",
    parallel=True, nogil=True, cache=True,
)
def _bwd_exchange_checkpoints(
    haps_t, evidence, kept, hazards, step, n_ck, s0, s1,
    first_info, last_info, base_raw_arr, ckpt_rows_all, ckpt_site_all,
    ckpt_prev_all, ckpt_gap_id_all, gap_rows_all,
):
    """Precompute stride-``step`` backward checkpoints once per sample batch for multi-chunk exchange scoring."""
    founders = haps_t.shape[1]
    states = founders * (founders + 1) // 2
    for s in prange(s1 - s0):
        sample = s0 + np.int64(s)
        row = np.empty(states, np.float64)
        maxima = np.empty(founders, np.float64)
        terms = np.empty(7, np.float64)
        hf = np.empty(founders, np.int16)
        first_f, last_f, base_raw = _fill_sample_bwd_ckpts(
            haps_t, evidence, kept, hazards, sample, step, n_ck,
            ckpt_rows_all[s], ckpt_site_all[s], ckpt_prev_all[s], ckpt_gap_id_all[s], gap_rows_all[s],
            row, maxima, terms, hf,
        )
        first_info[s] = first_f
        last_info[s] = last_f
        base_raw_arr[s] = base_raw


@kernel(
    overloads=(
        "i64, i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1]*11, b[1], i64*3, b,"
        " i64[1]*2, f64[1], f64[3], i64[2]*3, f64[3], f64[2], i64[1], f64[3], i64[1]*3, i64, f64, i64*3, f64[2]"
    ),
    cache=True,
    nogil=True,
)
def _score_exchange_job_iter(
    s, haps_t, evidence, kept, hazards,
    job_v, job_u, job_w, job_start, job_stop, job_stop_slot,
    bin_id, bin_job_off, bin_stops, bin_stop_lo, bin_stop_hi, bin_is_split,
    step, n_ck, s0, reuse_state,
    first_info, last_info, base_raw_arr, ckpt_rows_all, ckpt_site_all,
    ckpt_prev_all, ckpt_gap_id_all, gap_rows_all,
    fwd_rows_all, fwd_site_all, carry_bwd, carry_bin, carry_lo, carry_hi,
    founders, founders_f, states, n_bins, win_cap, deltas,
):
    """Score all deduplicated exchange jobs for one sample (outlined from _score_exchange_jobs_batch)."""
    sample = s0 + s
    row = np.empty(states, np.float64)
    maxima = np.empty(founders, np.float64)
    terms = np.empty(7, np.float64)
    hf = np.empty(founders, np.int16)
    if reuse_state:
        first_f = first_info[s]
        last_f = last_info[s]
        if last_f < 0:
            return
        fs = fwd_site_all[s]
        if fs < 0:
            return
        base_raw = base_raw_arr[s]
        ckpt_rows = ckpt_rows_all[s]
        ckpt_site = ckpt_site_all[s]
        ckpt_prev = ckpt_prev_all[s]
        ckpt_gap_id = ckpt_gap_id_all[s]
        gap_rows = gap_rows_all[s]
        fwd_row = fwd_rows_all[s]
    else:
        ckpt_rows = np.empty((n_ck, states), np.float64)
        ckpt_site = np.empty(n_ck, np.int64)
        ckpt_prev = np.empty(n_ck, np.int64)
        ckpt_gap_id = np.empty(n_ck, np.int64)
        gap_rows = np.empty((n_ck, states), np.float64)
        first_f, last_f, base_raw = _fill_sample_bwd_ckpts(
            haps_t, evidence, kept, hazards, sample, step, n_ck,
            ckpt_rows, ckpt_site, ckpt_prev, ckpt_gap_id, gap_rows,
            row, maxima, terms, hf,
        )
        if last_f < 0:
            return
        fwd_row = np.zeros(states, np.float64)
        fs = first_f

    bwd_win = np.empty((win_cap, states), np.float64)
    tmp = np.empty(states, np.float64)
    done = False
    for bi in range(n_bins):
        if done:
            break
        b = bin_id[bi]
        if b * step > last_f:
            done = True
            break
        s_lo = bin_stop_lo[bi]
        s_hi = bin_stop_hi[bi]
        is_split = bool(bin_is_split[bi])
        lo_s = s_lo
        hi_s = s_lo
        active_bwd = bwd_win
        if s_hi > s_lo and fs < bin_stops[s_hi - 1]:
            if is_split:
                active_bwd = carry_bwd[s]
            if is_split and carry_bin[s] == b:
                lo_s = s_lo + carry_lo[s]
                hi_s = s_lo + carry_hi[s]
            else:
                sub_stops = bin_stops[s_lo:s_hi]
                lo_s = s_lo + np.searchsorted(sub_stops, first_f, side="right")
                hi_s = s_lo + np.searchsorted(sub_stops, last_f, side="right")
                if lo_s < hi_s:
                    b_end = b + 2
                    if b_end >= n_ck or ckpt_site[b_end] == -1:
                        bf = last_f
                        cached_bp = ckpt_prev[0]
                        cached_gid = ckpt_gap_id[0]
                        if cached_gid < 0:
                            for q in range(states):
                                row[q] = 0.0
                    else:
                        bf = ckpt_site[b_end]
                        cached_bp = ckpt_prev[b_end]
                        cached_gid = ckpt_gap_id[b_end]
                        if cached_gid < 0:
                            for q in range(states):
                                row[q] = ckpt_rows[b_end, q]
                    has_ckpt_p = cached_bp >= first_f
                    u = hi_s - 1
                    while u >= lo_s:
                        if has_ckpt_p and cached_gid >= 0:
                            bp = cached_bp
                            gid_use = cached_gid
                            has_ckpt_p = False
                            cached_gid = np.int64(-1)
                            for q in range(states):
                                row[q] = gap_rows[gid_use, q]
                        else:
                            _site_terms(evidence[sample, bf], terms)
                            _emit_haps_row_mod(row, haps_t, bf, terms, hf, founders, -1, np.int16(0))
                            if has_ckpt_p:
                                bp = cached_bp
                                has_ckpt_p = False
                            else:
                                bp = _prev_info_site(evidence, kept, sample, bf, first_f)
                            transition(row, _gap_hazard_cost(hazards, np.int64(bp), np.int64(bf), founders_f), maxima)
                        while u >= lo_s and bin_stops[u] > bp:
                            dst = u - lo_s
                            for q in range(states):
                                active_bwd[dst, q] = row[q]
                            u -= 1
                        bf = bp
                if is_split:
                    carry_bin[s] = b
                    carry_lo[s] = lo_s - s_lo
                    carry_hi[s] = hi_s - s_lo

        j_lo = bin_job_off[bi]
        j_hi = bin_job_off[bi + 1]
        for j in range(j_lo, j_hi):
            start = job_start[j]
            if start > last_f:
                done = True
                break
            while fs < start:
                _site_terms(evidence[sample, fs], terms)
                _emit_haps_row_mod(fwd_row, haps_t, fs, terms, hf, founders, -1, np.int16(0))
                nxt = fs + 1
                mass = hazards[nxt]
                while not informative_at(evidence, kept, sample, nxt):
                    nxt += 1
                    mass += hazards[nxt]
                if nxt - fs > _LOCAL_PROBE:
                    transition(fwd_row, _gap_hazard_cost(hazards, np.int64(fs), np.int64(nxt), founders_f), maxima)
                else:
                    transition(fwd_row, np.float64(gap_cost(mass, founders_f)), maxima)
                fs = nxt
            stop = job_stop[j]
            if fs >= stop:
                continue
            v = job_v[j]
            u_f = job_u[j]
            w_f = job_w[j]
            has_diff = False
            for site in range(fs, stop):
                if site == fs or informative_at(evidence, kept, sample, site):
                    if _exchange_allele_code(haps_t, site, v, u_f, w_f) != haps_t[site, v]:
                        has_diff = True
                        break
            if not has_diff:
                continue

            for q in range(states):
                tmp[q] = fwd_row[q]
            _site_terms(evidence[sample, fs], terms)
            _emit_haps_row_mod(
                tmp, haps_t, fs, terms, hf, founders, v,
                _exchange_allele_code(haps_t, fs, v, u_f, w_f),
            )
            mass = 0.0
            prev_site = fs
            for site in range(fs + 1, stop):
                mass += hazards[site]
                if informative_at(evidence, kept, sample, site):
                    if site - prev_site > _LOCAL_PROBE:
                        transition(tmp, _gap_hazard_cost(hazards, np.int64(prev_site), np.int64(site), founders_f), maxima)
                    else:
                        transition(tmp, np.float64(gap_cost(mass, founders_f)), maxima)
                    _site_terms(evidence[sample, site], terms)
                    _emit_haps_row_mod(
                        tmp, haps_t, site, terms, hf, founders, v,
                        _exchange_allele_code(haps_t, site, v, u_f, w_f),
                    )
                    prev_site = site
                    mass = 0.0

            if stop > last_f:
                score = row_max(tmp)
            else:
                slot = job_stop_slot[j]
                if slot >= 0:
                    w_idx = (s_lo + slot) - lo_s
                    score = tmp[0] + active_bwd[w_idx, 0]
                    for q in range(1, states):
                        val = tmp[q] + active_bwd[w_idx, q]
                        if val > score:
                            score = val
                else:
                    b_end = (stop // step) + 1
                    if b_end >= n_ck or ckpt_site[b_end] == -1:
                        bf = last_f
                        cached_bp = ckpt_prev[0]
                        cached_gid = ckpt_gap_id[0]
                        if cached_gid < 0:
                            for q in range(states):
                                row[q] = 0.0
                    else:
                        bf = ckpt_site[b_end]
                        cached_bp = ckpt_prev[b_end]
                        cached_gid = ckpt_gap_id[b_end]
                        if cached_gid < 0:
                            for q in range(states):
                                row[q] = ckpt_rows[b_end, q]
                    has_ckpt_p = cached_bp >= first_f
                    while True:
                        if has_ckpt_p and cached_gid >= 0:
                            bp = cached_bp
                            gid_use = cached_gid
                            has_ckpt_p = False
                            cached_gid = np.int64(-1)
                            for q in range(states):
                                row[q] = gap_rows[gid_use, q]
                        else:
                            _site_terms(evidence[sample, bf], terms)
                            _emit_haps_row_mod(row, haps_t, bf, terms, hf, founders, -1, np.int16(0))
                            if has_ckpt_p:
                                bp = cached_bp
                                has_ckpt_p = False
                            else:
                                bp = _prev_info_site(evidence, kept, sample, bf, first_f)
                            transition(row, _gap_hazard_cost(hazards, np.int64(bp), np.int64(bf), founders_f), maxima)
                        if stop > bp:
                            break
                        bf = bp
                    score = tmp[0] + row[0]
                    for q in range(1, states):
                        val = tmp[q] + row[q]
                        if val > score:
                            score = val
            deltas[s, j] = score - base_raw
    if reuse_state:
        fwd_site_all[s] = -1 if done else fs


@kernel(
    overloads=(
        "i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1]*6, i64[1]*5, b[1], "
        "i64*5, b, i64[1]*2, f64[1], f64[3], i64[2]*3, f64[3], f64[2], i64[1], f64[3], i64[1]*3, f64[2]"
    ),
    parallel=True, nogil=True, cache=True,
)
def _score_exchange_jobs_batch(
    haps_t, evidence, kept, hazards,
    job_v, job_u, job_w, job_start, job_stop, job_stop_slot,
    bin_id, bin_job_off, bin_stops, bin_stop_lo, bin_stop_hi, bin_is_split,
    step, n_ck, max_short, s0, s1, reuse_state,
    first_info, last_info, base_raw_arr, ckpt_rows_all, ckpt_site_all,
    ckpt_prev_all, ckpt_gap_id_all, gap_rows_all,
    fwd_rows_all, fwd_site_all, carry_bwd, carry_bin, carry_lo, carry_hi, deltas,
):
    """Exact per-sample delta scores for deduplicated exchange runs in ``O(S (L + sum l_j) K^2)`` time.

    Uses one ``O(sqrt(L) K^2)`` backward checkpoint pass per sample (reused from ``ckpt_rows_all`` when
    ``reuse_state`` is True across start-sorted chunks), carries one forward DP vector monotonically across
    start-sorted jobs, resolves short-job right boundaries via a per-bin local backward window (at most
    ``2 L`` sites total across all bins, persisted in ``carry_bwd`` for any bin split across chunks), and
    resolves long-job right boundaries (``l_j > step``) from the nearest checkpoint to the right.
    """
    founders = haps_t.shape[1]
    founders_f = float(founders)
    states = founders * (founders + 1) // 2
    n_bins = len(bin_id)
    win_cap = max_short if max_short > 0 else 1
    for s in prange(s1 - s0):
        _score_exchange_job_iter(
            np.int64(s), haps_t, evidence, kept, hazards,
            job_v, job_u, job_w, job_start, job_stop, job_stop_slot,
            bin_id, bin_job_off, bin_stops, bin_stop_lo, bin_stop_hi, bin_is_split,
            step, n_ck, s0, np.bool_(reuse_state),
            first_info, last_info, base_raw_arr, ckpt_rows_all, ckpt_site_all,
            ckpt_prev_all, ckpt_gap_id_all, gap_rows_all,
            fwd_rows_all, fwd_site_all, carry_bwd, carry_bin, carry_lo, carry_hi,
            founders, founders_f, states, n_bins, win_cap, deltas,
        )


def _score_exchange_exact_local(
    haps: np.ndarray,
    haps_called: np.ndarray,
    evidence: np.ndarray,
    kept: np.ndarray,
    hazards: np.ndarray,
    jobs: list[tuple[int, int, int, int, int, list[int]]],
    non_copy: list[dict[str, Any]],
    current: float,
    floor: float,
    record: dict[str, Any],
) -> list[tuple[float, dict[str, Any], np.ndarray]]:
    """Score deduplicated exchange jobs with bounded-RAM checkpointed boundary messages (zero ``x_buf``)."""
    samples = int(evidence.shape[0])
    founders, sites = haps.shape
    if not jobs or not samples:
        return []
    haps_t = frozen(np.ascontiguousarray(haps.T, np.int16), np.int16)
    states = founders * (founders + 1) // 2
    workers = max(1, min(samples, get_num_threads()))
    max_jobs = max(1, _EXCHANGE_DELTA_BATCH_BYTES // max(1, 8 * workers))
    step = max(CHECKPOINT_MIN_STEP, int(math.sqrt(0.5 * float(sites))))
    n_ck = (sites - 1) // step + 1
    description = math.log(2 * (sites - 1) * founders * (founders - 2)) if sites >= 2 and founders >= 3 else math.inf

    # Pre-sort all jobs globally by start bin and start site so one backward+forward DP pass serves every chunk.
    order = sorted(range(len(jobs)), key=lambda i: (jobs[i][3] // step, jobs[i][3], jobs[i][4], i))
    n_total = len(order)
    job_v = np.empty(n_total, np.int64)
    job_u = np.empty(n_total, np.int64)
    job_w = np.empty(n_total, np.int64)
    job_start = np.empty(n_total, np.int64)
    job_stop = np.empty(n_total, np.int64)
    job_stop_slot = np.full(n_total, -1, np.int64)
    ordered_cands: list[list[int]] = []
    for pos, oi in enumerate(order):
        v_i, u_i, w_i, left, right, c_ids = jobs[oi]
        job_v[pos] = v_i
        job_u[pos] = u_i
        job_w[pos] = w_i
        job_start[pos] = left
        job_stop[pos] = right
        ordered_cands.append(c_ids)

    gb_ids: list[int] = []
    gb_ranges: list[tuple[int, int]] = []
    all_bin_stops: list[int] = []
    gb_stop_off: list[int] = [0]
    p = 0
    while p < n_total:
        b = int(job_start[p]) // step
        q = p + 1
        while q < n_total and int(job_start[q]) // step == b:
            q += 1
        limit_stop = (b + 2) * step
        shorts = sorted({int(job_stop[k]) for k in range(p, q) if int(job_stop[k]) < limit_stop})
        stop_map = {st: si for si, st in enumerate(shorts)}
        for k in range(p, q):
            st = int(job_stop[k])
            if st < limit_stop:
                job_stop_slot[k] = stop_map[st]
        gb_ids.append(b)
        gb_ranges.append((p, q))
        all_bin_stops.extend(shorts)
        gb_stop_off.append(len(all_bin_stops))
        p = q
    bin_stops_arr = np.asarray(all_bin_stops, np.int64)

    # Pack whole global bins up to max_jobs; split an individual bin only when its own job count exceeds max_jobs.
    raw_chunks: list[list[tuple[int, int, int]]] = []
    cur_chunk: list[tuple[int, int, int]] = []
    cur_count = 0
    gb_uses = [0] * len(gb_ids)
    for gb, (jp, jq) in enumerate(gb_ranges):
        cnt = jq - jp
        if cnt <= max_jobs:
            if cur_count + cnt > max_jobs and cur_chunk:
                raw_chunks.append(cur_chunk)
                cur_chunk = []
                cur_count = 0
            cur_chunk.append((gb, jp, jq))
            cur_count += cnt
            gb_uses[gb] += 1
        else:
            if cur_chunk:
                raw_chunks.append(cur_chunk)
                cur_chunk = []
                cur_count = 0
            for k in range(jp, jq, max_jobs):
                k1 = min(k + max_jobs, jq)
                raw_chunks.append([(gb, k, k1)])
                gb_uses[gb] += 1
    if cur_chunk:
        raw_chunks.append(cur_chunk)

    gb_split = [gb_uses[gb] > 1 and gb_stop_off[gb + 1] > gb_stop_off[gb] for gb in range(len(gb_ids))]
    max_split_short = max(
        (gb_stop_off[gb + 1] - gb_stop_off[gb] for gb in range(len(gb_ids)) if gb_split[gb]),
        default=0,
    )

    all_cand_meta: list[tuple[int, int]] = []
    chunks = []
    max_chunk_jobs = 0
    for items in raw_chunks:
        c0 = items[0][1]
        c1 = items[-1][2]
        n_c = c1 - c0
        if n_c > max_chunk_jobs:
            max_chunk_jobs = n_c
        c_bin_id = np.asarray([gb_ids[gb] for gb, _, _ in items], np.int64)
        c_job_off = np.asarray([0, *(jq - c0 for _, _, jq in items)], np.int64)
        c_stop_lo = np.asarray([gb_stop_off[gb] for gb, _, _ in items], np.int64)
        c_stop_hi = np.asarray([gb_stop_off[gb + 1] for gb, _, _ in items], np.int64)
        c_is_split = np.asarray([gb_split[gb] for gb, _, _ in items], np.bool_)
        c_max_short = max(
            (gb_stop_off[gb + 1] - gb_stop_off[gb] for gb, _, _ in items if not gb_split[gb]),
            default=0,
        )
        c_refs: list[tuple[int, int, np.ndarray]] = []
        for pos in range(c0, c1):
            for ci in ordered_cands[pos]:
                ri = len(all_cand_meta)
                all_cand_meta.append((pos, ci))
                car_arr = np.asarray(non_copy[ci]["carriers"], np.intp)
                if car_arr.size > 1 and np.any(car_arr[1:] < car_arr[:-1]):
                    car_arr = np.sort(car_arr)
                c_refs.append((pos - c0, ri, car_arr))
        chunks.append((c0, c1, c_bin_id, c_job_off, c_stop_lo, c_stop_hi, c_is_split, c_max_short, c_refs))

    multi_chunk = len(chunks) > 1
    s_batch = min(samples, max(1, _EXCHANGE_DELTA_BATCH_BYTES // max(1, 8 * max_chunk_jobs)))
    if multi_chunk:
        per_s_ckpt = max(1, 8 * (2 * n_ck + 1 + max_split_short) * states + 24 * n_ck)
        s_batch = min(s_batch, max(1, _BWD_CKPT_ONE_LEVEL_BYTES // per_s_ckpt))

    deltas_flat = np.empty(s_batch * max_chunk_jobs, np.float64)
    j_gain = np.zeros(n_total, np.float64)
    j_max = np.full(n_total, -np.inf, np.float64)
    j_neg = np.zeros(n_total, np.float64)
    c_pos = [0.0] * len(all_cand_meta)
    c_max = [-math.inf] * len(all_cand_meta)

    if multi_chunk:
        first_info = np.empty(s_batch, np.int64)
        last_info = np.empty(s_batch, np.int64)
        base_raw_arr = np.empty(s_batch, np.float64)
        ckpt_rows_all = np.empty((s_batch, n_ck, states), np.float64)
        ckpt_site_all = np.empty((s_batch, n_ck), np.int64)
        ckpt_prev_all = np.empty((s_batch, n_ck), np.int64)
        ckpt_gap_id_all = np.empty((s_batch, n_ck), np.int64)
        gap_rows_all = np.empty((s_batch, n_ck, states), np.float64)
        fwd_rows_all = np.empty((s_batch, states), np.float64)
        fwd_site_all = np.empty(s_batch, np.int64)
        carry_bwd = (
            np.empty((s_batch, max_split_short, states), np.float64)
            if max_split_short > 0
            else np.empty((0, 0, 0), np.float64)
        )
        carry_bin = np.empty(s_batch, np.int64)
        carry_lo = np.empty(s_batch, np.int64)
        carry_hi = np.empty(s_batch, np.int64)
    else:
        empty1_i = np.empty(0, np.int64)
        empty1_f = np.empty(0, np.float64)
        empty2_i = np.empty((0, 0), np.int64)
        empty2_f = np.empty((0, 0), np.float64)
        empty3_f = np.empty((0, 0, 0), np.float64)
        first_info = last_info = fwd_site_all = carry_bin = carry_lo = carry_hi = empty1_i
        base_raw_arr = empty1_f
        ckpt_site_all = ckpt_prev_all = ckpt_gap_id_all = empty2_i
        fwd_rows_all = empty2_f
        ckpt_rows_all = gap_rows_all = carry_bwd = empty3_f

    for s0 in range(0, samples, s_batch):
        s1 = min(s0 + s_batch, samples)
        n_s = s1 - s0
        if multi_chunk:
            fi = first_info[:n_s]
            li = last_info[:n_s]
            br = base_raw_arr[:n_s]
            ckr = ckpt_rows_all[:n_s]
            cks = ckpt_site_all[:n_s]
            ckp = ckpt_prev_all[:n_s]
            ckg = ckpt_gap_id_all[:n_s]
            gwr = gap_rows_all[:n_s]
            fwr = fwd_rows_all[:n_s]
            fws = fwd_site_all[:n_s]
            cbw = carry_bwd[:n_s] if max_split_short > 0 else carry_bwd
            cbin = carry_bin[:n_s]
            clo = carry_lo[:n_s]
            chi = carry_hi[:n_s]
            _bwd_exchange_checkpoints(
                haps_t, evidence, kept, hazards, step, n_ck, s0, s1, fi, li, br, ckr, cks, ckp, ckg, gwr,
            )
            fwr.fill(0.0)
            np.copyto(fws, fi, where=li >= 0)
            fws[li < 0] = -1
            cbin.fill(-1)
        else:
            fi = last_info
            li = last_info
            br = base_raw_arr
            ckr = ckpt_rows_all
            cks = ckpt_site_all
            ckp = ckpt_prev_all
            ckg = ckpt_gap_id_all
            gwr = gap_rows_all
            fwr = fwd_rows_all
            fws = fwd_site_all
            cbw = carry_bwd
            cbin = carry_bin
            clo = carry_lo
            chi = carry_hi

        for c0, c1, c_bin_id, c_job_off, c_stop_lo, c_stop_hi, c_is_split, c_max_short, c_refs in chunks:
            n_jobs = c1 - c0
            sub = deltas_flat[: n_s * n_jobs].reshape((n_s, n_jobs))
            sub.fill(0.0)
            _score_exchange_jobs_batch(
                haps_t, evidence, kept, hazards,
                job_v[c0:c1], job_u[c0:c1], job_w[c0:c1], job_start[c0:c1], job_stop[c0:c1], job_stop_slot[c0:c1],
                c_bin_id, c_job_off, bin_stops_arr, c_stop_lo, c_stop_hi, c_is_split,
                step, n_ck, c_max_short, s0, s1, multi_chunk,
                fi, li, br, ckr, cks, ckp, ckg, gwr, fwr, fws, cbw, cbin, clo, chi, sub,
            )
            j_gain[c0:c1] += sub.sum(axis=0)
            np.maximum(j_max[c0:c1], sub.max(axis=0), out=j_max[c0:c1])
            j_neg[c0:c1] += np.minimum(sub, 0.0).sum(axis=0)
            for lpos, ri, car_arr in c_refs:
                lo_c = int(np.searchsorted(car_arr, s0, side="left"))
                hi_c = int(np.searchsorted(car_arr, s1, side="left"))
                if hi_c > lo_c:
                    d_car = sub[car_arr[lo_c:hi_c] - s0, lpos]
                    c_pos[ri] += float(np.maximum(d_car, 0.0).sum())
                    dm = float(d_car.max())
                    if dm > c_max[ri]:
                        c_max[ri] = dm

    passing_out: list[tuple[float, dict[str, Any], np.ndarray]] = []
    for ri, (pos, ci) in enumerate(all_cand_meta):
        cand = non_copy[ci]
        gain = float(j_gain[pos])
        without_top = float(gain - j_max[pos])
        cand.update(gain=gain, gain_without_top=without_top, F_before=current, F_after=current + gain)
        record["scored"] += 1
        if gain > floor and without_top > floor:
            backed = float(j_neg[pos] + c_pos[ri])
            residual = backed - max(0.0, c_max[ri])
            if backed - description <= floor or residual <= floor:
                continue
            cand.update(
                carrier_backed_gain=backed, carrier_residual=residual,
                edit_code_nats=description, component_sites=int(sites),
            )
            record["passing"] += 1
            passing_out.append((
                gain, cand,
                _make_exchange_row(
                    haps_called, kept, int(cand["v"]), int(cand["u"]), int(cand["w"]),
                    int(cand["start"]), int(cand["stop"]),
                ),
            ))
    return passing_out


def _accepts_changed_blocks(fn: Any) -> bool:
    """True when ``fn`` accepts a ``changed_blocks`` keyword argument (or ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    param = params.get("changed_blocks")
    if param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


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
    max_rounds: int | None = None,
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
    build_accepts_changed = _accepts_changed_blocks(build)
    commit = getattr(build, "commit", None)
    commit_accepts_changed = commit is not None and _accepts_changed_blocks(commit)
    committed: float | None = None
    cached_base: np.ndarray | None = None
    round_cap = _exchange_round_cap(founders) if max_rounds is None else max(0, int(max_rounds))
    for _ in range(round_cap):
        haps = coded_alleles(panels, rows, latent)
        haps_called = np.ascontiguousarray(np.where(haps >= 0, haps, -1), dtype=np.int8)
        if candidates is _default_candidates:
            states, state_prob, alt_states, alt_prob = posterior_paint(haps, evidence, kept, hazards)
            partner = posterior_locked_partners(
                frozen(states, np.int16),
                frozen(state_prob, np.float32),
                frozen(alt_states, np.int16),
                frozen(alt_prob, np.float32),
                founders,
                max(1, int(team.threads())),
            )
            found = _candidates_posterior_impl(
                states, state_prob, alt_states, alt_prob, partner, max_ext_mult=int(_EXCHANGE_MAX_SITES_PER_FOUNDER)
            )
            del state_prob, alt_states, alt_prob
        else:
            states = paint(haps, evidence, kept, hazards)
            partner = locked_partners(frozen(states, np.int16), founders, max(1, int(team.threads())))
            found = candidates(states, partner)
        found, capped = _cap_exchange_candidates(found, states, haps_called, kept, founders)
        record: dict[str, Any] = dict(candidates=len(found) + capped, copies=0, scored=0, passing=0, F=None)
        if capped:
            record["capped_candidates"] = capped
        report["rounds"].append(record)
        full_prefix = np.concatenate([[0], np.cumsum([int(p.rows + 1 > row_capacity) for p in panels], dtype=np.int64)])
        non_copy: list[dict[str, Any]] = []
        jobs: list[tuple[int, int, int, int, int, list[int]]] = []
        job_index: dict[tuple[int, int, int, bytes], int] = {}
        for candidate in found:
            left, right = int(candidate["start"]), int(candidate["stop"])
            v_i, u_i, w_i = int(candidate["v"]), int(candidate["u"]), int(candidate["w"])
            x = _make_exchange_row(haps_called, kept, v_i, u_i, w_i, left, right)
            if _is_copy_numba(x, haps_called, left, right, kept):
                record["copies"] += 1
                continue
            sites_mask = np.asarray(kept[left:right])
            rv = haps_called[v_i, left:right]
            ru = haps_called[u_i, left:right]
            rw = haps_called[w_i, left:right]
            called = sites_mask & (rv >= 0) & (ru >= 0) & (rw >= 0)
            candidate.update(
                changed_sites=int((x != rv).sum()),
                dose_off_sites=int((called & (rv == ru) & (rw != rv)).sum()),
                start_bp=int(positions[left]),
                stop_bp=int(positions[right - 1]),
            )
            fb = int(np.searchsorted(offsets, left, side="right") - 1)
            lb = int(np.searchsorted(offsets, right - 1, side="right") - 1)
            if full_prefix[lb + 1] > full_prefix[fb]:
                raise InvariantError("a block cannot hold more prepared rows than the int16 code of uncalled alleles")
            ci = len(non_copy)
            non_copy.append(candidate)
            key = (v_i, left, right, hashlib.blake2b(x, digest_size=32).digest())
            existing = job_index.get(key)
            if existing is not None:
                jobs[existing][5].append(ci)
            else:
                job_index[key] = len(jobs)
                jobs.append((v_i, u_i, w_i, left, right, [ci]))
        if not non_copy:
            break
        base_engine = build(panels, latent)
        exact_local = _is_exact_site_engine(base_engine)
        passing_trials: list[tuple[float, dict[str, Any], list[tuple], list[list[Any]]]] = []
        base: np.ndarray | None = None
        current = 0.0
        if exact_local:
            base = (
                cached_base
                if cached_base is not None
                else np.asarray(base_engine.per_sample(rows, team), np.float64)
            )
            cached_base = None
            current = float(base.sum())
            record["F"] = current
            if committed is not None:
                report["accepted"][-1]["F_recheck"] = current
                if current < committed - floor:
                    raise InvariantError("an exchange commitment lowered the exact objective")
            local_passing = _score_exchange_exact_local(
                haps, haps_called, evidence, kept, hazards, jobs, non_copy, current, floor, record,
            )
            if local_passing:
                calls = released_alleles(panels, rows)
                for gain, cand, x_keep in local_passing:
                    left, right = int(cand["start"]), int(cand["stop"])
                    vr, ur, wr = (calls[cand[name], left:right] for name in ("v", "u", "w"))
                    x_rel = np.where(kept[left:right], exchange_row(vr, ur, wr), vr).astype(np.int8)
                    passing_trials.append((gain, cand, _entries(cand, x_keep, x_rel, rows, offsets), []))
        else:
            # Test-stub-only fallback when `build` does not return the stage's `_ExchangeScorer`.
            # Guard candidate count because each candidate runs full-component `engine.per_sample`.
            if len(non_copy) > _EXCHANGE_FALLBACK_MAX_CANDIDATES:
                raise InvariantError(
                    f"non-exact exchange_pass fallback is for test stubs and supports at most "
                    f"{_EXCHANGE_FALLBACK_MAX_CANDIDATES} candidates (got {len(non_copy)})"
                )
            cached_base = None
            calls = released_alleles(panels, rows)
            trials = []
            for cand in non_copy:
                left, right = int(cand["start"]), int(cand["stop"])
                x_arr = _make_exchange_row(
                    haps_called, kept, int(cand["v"]), int(cand["u"]), int(cand["w"]), left, right
                )
                vr, ur, wr = (calls[cand[name], left:right] for name in ("v", "u", "w"))
                x_rel = np.where(kept[left:right], exchange_row(vr, ur, wr), vr).astype(np.int8)
                trials.append((cand, _entries(cand, x_arr, x_rel, rows, offsets)))
            for batch in _batches(trials, panels, row_capacity):
                trial_panels, trial_latent, paths = list(panels), list(latent), []
                pending_by_block: dict[int, list[tuple[int, int, int, np.ndarray, np.ndarray]]] = {}
                for cand, entries in batch:
                    path = rows.copy()
                    for block, source, start, stop, alleles, released in entries:
                        items = pending_by_block.setdefault(block, [])
                        path[cand["v"], block] = panels[block].rows + len(items)
                        items.append((source, start, stop, alleles, released))
                    paths.append(path)
                for block, items in pending_by_block.items():
                    trial_panels[block], trial_latent[block] = _append_exchange_rows(
                        panels[block], latent[block], items
                    )
                engine = (
                    build(trial_panels, trial_latent, changed_blocks=tuple(pending_by_block))
                    if build_accepts_changed
                    else build(trial_panels, trial_latent)
                )
                base = np.asarray(engine.per_sample(rows, team), np.float64)
                current = float(base.sum())
                if record["F"] is None:
                    record["F"] = current
                    if committed is not None:
                        report["accepted"][-1]["F_recheck"] = current
                        if current < committed - floor:
                            raise InvariantError("an exchange commitment lowered the exact objective")
                for (cand, entries), path in zip(batch, paths, strict=True):
                    delta = np.asarray(engine.per_sample(path, team), np.float64) - base
                    gain = float(delta.sum())
                    without_top = float(delta.sum() - delta.max())
                    cand.update(gain=gain, gain_without_top=without_top, F_before=current, F_after=current + gain)
                    record["scored"] += 1
                    if gain > floor and without_top > floor:
                        backed, residual, description = shared_exchange_support(
                            delta, cand["carriers"], founders, haps.shape[1]
                        )
                        if backed - description <= floor or residual <= floor:
                            continue
                        cand.update(carrier_backed_gain=backed, carrier_residual=residual,
                                    edit_code_nats=description, component_sites=int(haps.shape[1]))
                        record["passing"] += 1
                        changes = [[int(s), float(delta[s])] for s in np.flatnonzero(delta != 0.0)]
                        passing_trials.append((gain, cand, entries, changes))
        if not passing_trials:
            break
        # Compute tie classes once outside verification; bucket tied classes by mirror- and row-order-invariant
        # scalar span keys before hashing full-length rows, and memoize both keys by candidate index (ACT-16).
        gains = [float(item[0]) for item in passing_trials]
        f_scale = max(
            max(abs(float(item[1]["F_before"])), abs(float(item[1]["F_after"])))
            for item in passing_trials
        )
        tie_q = ties.quantum("refine_F", f_scale)
        cls_res = ties.tie_classes(gains, tie_q, descending=True)
        scalar_ctx: tuple[np.ndarray, int, int] | None = None
        digest_ctx: tuple[np.ndarray, list[bytes]] | None = None
        scalar_cache: dict[int, tuple[int, int, int]] = {}
        digest_cache: dict[int, bytes] = {}

        def _scalar_tie_key(idx: int) -> tuple[int, int, int]:
            nonlocal scalar_ctx
            hit = scalar_cache.get(idx)
            if hit is not None:
                return hit
            if scalar_ctx is None:
                kept_arr = np.asarray(kept, dtype=np.bool_)
                kept_prefix = np.concatenate([[0], np.cumsum(kept_arr, dtype=np.int64)])
                scalar_ctx = (kept_prefix, int(kept_prefix[-1]), haps.shape[1])
            kept_prefix, n_kept, total_sites = scalar_ctx
            cand = passing_trials[idx][1]
            left, right = int(cand["start"]), int(cand["stop"])
            hit = (
                abs((int(kept_prefix[left]) + int(kept_prefix[right])) - n_kept),
                abs((left + right) - total_sites),
                right - left,
            )
            scalar_cache[idx] = hit
            return hit

        def _digest_tie_key(idx: int) -> bytes:
            nonlocal digest_ctx
            hit = digest_cache.get(idx)
            if hit is not None:
                return hit
            if digest_ctx is None:
                kept_arr = np.asarray(kept, dtype=np.bool_)
                haps_kept = np.ascontiguousarray(haps_called[:, kept_arr])
                base_d0 = [_row_mirror_digest(haps_kept[k]) for k in range(founders)]
                base_d1 = [_row_mirror_digest(_flip_row(haps_kept[k])) for k in range(founders)]
                digest_ctx = (kept_arr, base_d0, base_d1)
            kept_arr, base_d0, base_d1 = digest_ctx
            _, cand, ent, _ = passing_trials[idx]
            v_idx = int(cand["v"])
            row_v = haps_called[v_idx].copy()
            left, right = int(cand["start"]), int(cand["stop"])
            row_v[left:right] = np.concatenate([np.asarray(e[4], dtype=np.int8) for e in ent])
            row_kept = row_v[kept_arr]
            d0 = list(base_d0)
            d1 = list(base_d1)
            d0[v_idx] = _row_mirror_digest(row_kept)
            d1[v_idx] = _row_mirror_digest(_flip_row(row_kept))
            hit = _panel_swap_mirror_digest(d0, d1)
            digest_cache[idx] = hit
            return hit

        def _iter_decision_order():
            order = cls_res.order.tolist()
            cls_of = cls_res.classes.tolist()
            n_ord = len(order)
            pos = 0
            while pos < n_ord:
                c_id = cls_of[order[pos]]
                end = pos + 1
                while end < n_ord and cls_of[order[end]] == c_id:
                    end += 1
                members = order[pos:end]
                pos = end
                if float(cls_res.spans[c_id]) > ties.WIDE_CLASS_QUANTA * tie_q:
                    m_len = len(members)
                    alive = [True] * m_len
                    head = 0
                    tail = 0
                    heap: list[tuple[tuple[int, int, int], int]] = []
                    while head < m_len:
                        top_g = gains[members[head]]
                        if top_g <= floor:
                            return
                        while tail < m_len and gains[members[tail]] >= top_g - tie_q:
                            heapq.heappush(heap, (_scalar_tie_key(members[tail]), tail))
                            tail += 1
                        while heap and not alive[heap[0][1]]:
                            heapq.heappop(heap)
                        if not heap:
                            break
                        best_skey = heap[0][0]
                        tied_pos: list[int] = []
                        while heap and heap[0][0] == best_skey:
                            _, p_idx = heapq.heappop(heap)
                            if alive[p_idx]:
                                tied_pos.append(p_idx)
                        if len(tied_pos) == 1:
                            win_pos = tied_pos[0]
                        else:
                            win_pos = min(tied_pos, key=lambda p_idx: _digest_tie_key(members[p_idx]))
                            for p_idx in tied_pos:
                                if p_idx != win_pos:
                                    heapq.heappush(heap, (best_skey, p_idx))
                        alive[win_pos] = False
                        while head < m_len and not alive[head]:
                            head += 1
                        yield members[win_pos]
                else:
                    if max(gains[i] for i in members) <= floor:
                        return
                    if len(members) == 1:
                        yield members[0]
                    else:
                        buckets: dict[tuple[int, int, int], list[int]] = {}
                        for idx in members:
                            buckets.setdefault(_scalar_tie_key(idx), []).append(idx)
                        for skey in sorted(buckets):
                            idxs = buckets[skey]
                            if len(idxs) > 1:
                                idxs.sort(key=_digest_tie_key)
                            yield from idxs

        accepted_winner = False
        rejections = 0
        candidate: dict[str, Any] = {}
        entries: list[tuple] = []
        changes: list[list[Any]] = []
        verify_fn = getattr(base_engine, "verify_interval", None) if exact_local else None
        base_win = getattr(base_engine, "_windows", None) if exact_local else None
        base_partial = getattr(base_win, "partial", None) if base_win is not None else None
        for win_idx in _iter_decision_order():
            if gains[win_idx] <= floor:
                record["passing"] -= 1
                continue
            if exact_local and rejections >= _EXCHANGE_MAX_VERIFY_REJECTIONS:
                record["verify_recheck_cap_reached"] = True
                break
            _, candidate, entries, changes = passing_trials[win_idx]
            changed_blocks = tuple(dict.fromkeys(int(e[0]) for e in entries))
            left_c, right_c = int(candidate["start"]), int(candidate["stop"])
            v_c = int(candidate["v"])
            # After an initial verification rejection, reuse base_engine's exact boundary checkpoints
            # on self._windows when the edited interval adds no new partial sites, keeping even 32
            # repeated rejections fast while preserving 100% exact verification on _ExchangeScorer.
            use_fast_verify = False
            next_base: np.ndarray | None = None
            if exact_local and base is not None and rejections >= 1 and verify_fn is not None and base_partial is not None:
                x_concat = np.concatenate([np.asarray(e[4], np.int8) for e in entries])
                if not np.any((x_concat < 0) & kept[left_c:right_c] & ~base_partial[left_c:right_c]):
                    edit_codes = np.where(x_concat >= 0, x_concat, _PRIVATE_UNCALLED).astype(np.int16)
                    next_base = np.asarray(
                        verify_fn(rows, v_c, left_c, right_c, edit_codes, team), np.float64
                    )
                    use_fast_verify = True
            if use_fast_verify and next_base is not None and base is not None:
                win_delta = next_base - base
                win_gain = float(win_delta.sum())
                win_without_top = float(win_gain - win_delta.max())
                win_backed, win_res, win_desc = shared_exchange_support(
                    win_delta, candidate["carriers"], founders, haps.shape[1]
                )
                if win_gain <= floor or win_without_top <= floor or win_backed - win_desc <= floor or win_res <= floor:
                    record["passing"] -= 1
                    rejections += 1
                    continue
            trial_panels, trial_latent = list(panels), list(latent)
            trial_rows = rows.copy()
            trial_entries: list[tuple] = []
            for block, source, start, stop, alleles, released in entries:
                panel = trial_panels[block]
                trial_latent[block] = extended_identity(trial_latent[block], panel.rows, panel.sites, source, start, stop)
                trial_panels[block] = with_exchange_row(panel, source, start, stop, alleles, released)
                trial_rows[v_c, block] = panel.rows
                trial_entries.append(
                    (block, source, start, stop, -1, np.asarray(alleles, np.int8), np.asarray(released, np.int8))
                )
            if exact_local and base is not None:
                if not use_fast_verify or next_base is None:
                    verify_engine = (
                        build(trial_panels, trial_latent, changed_blocks=changed_blocks)
                        if build_accepts_changed
                        else build(trial_panels, trial_latent)
                    )
                    next_base = np.asarray(verify_engine.per_sample(trial_rows, team), np.float64)
                    win_delta = next_base - base
                    win_gain = float(win_delta.sum())
                    win_without_top = float(win_gain - win_delta.max())
                    win_backed, win_res, win_desc = shared_exchange_support(
                        win_delta, candidate["carriers"], founders, haps.shape[1]
                    )
                    if win_gain <= floor or win_without_top <= floor or win_backed - win_desc <= floor or win_res <= floor:
                        record["passing"] -= 1
                        rejections += 1
                        continue
                candidate.update(
                    gain=win_gain, gain_without_top=win_without_top,
                    F_before=current, F_after=current + win_gain,
                    carrier_backed_gain=win_backed, carrier_residual=win_res, edit_code_nats=win_desc,
                )
                changes = [[int(s), float(win_delta[s])] for s in np.flatnonzero(win_delta != 0.0)]
                cached_base = next_base
            panels, latent, rows = trial_panels, trial_latent, trial_rows
            entries_out.extend(trial_entries)
            if commit is not None:
                if commit_accepts_changed:
                    commit(panels, latent, changed_blocks=changed_blocks)
                else:
                    commit(panels, latent)
            accepted_winner = True
            break
        if not accepted_winner:
            break
        committed = float(candidate["F_after"])
        report["accepted"].append(
            dict(candidate, sample_gains=changes, rows=len(entries), round=len(report["rounds"]) - 1)
        )
    else:
        if round_cap > 0:
            report["round_cap_reached"] = True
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
    scratch=None,
):
    """Price the union of each group's exact coarse-grid bracket in bounded chunks and select each group's
    best cut symmetrically (preferring block-boundary cuts on flat plateaus, then plateau midpoint, center
    distance, and lazily computed mirror-invariant pair content on actual ties only)."""
    founders = len(haps)
    pairs = founders * (founders - 1) // 2
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    # Production always uses _StreamedPricer; `_price_requests` override is a test-stub-only hook.
    use_streamed = _price_requests is _default_price_requests
    chunk = _stream_chunk_cuts(founders, len(evidence)) if use_streamed else _pricing_chunk_cuts(founders, len(evidence))

    span_start = max(1, int(brackets_lo.min()))
    span_stop = min(len(objective), int(brackets_hi.max()) + 1)
    lo_list = np.asarray(brackets_lo, dtype=np.int64).tolist()
    hi_list = np.asarray(brackets_hi, dtype=np.int64).tolist()
    order_lo = np.argsort(brackets_lo, kind="mergesort").tolist()

    def _iter_active_chunks():
        ptr = 0
        n_groups = len(order_lo)
        active_set: list[int] = []
        for lo in range(span_start, span_stop, chunk):
            hi = min(lo + chunk, span_stop)
            if active_set:
                active_set = [g for g in active_set if hi_list[g] >= lo]
            while ptr < n_groups and lo_list[order_lo[ptr]] < hi:
                g = order_lo[ptr]
                if hi_list[g] >= lo:
                    active_set.append(g)
                ptr += 1
            if active_set:
                yield lo, hi, active_set

    samples = len(evidence)
    if use_streamed:
        targets = [int(objective[hi - 1]) for _, hi, _ in _iter_active_chunks()]
        if not targets:
            return []
        targets_arr = np.asarray(targets, np.int64)
        haps_t: np.ndarray | None = np.ascontiguousarray(np.asarray(haps, np.int16).T)
        s_batch = _stream_sample_batch(len(targets_arr), founders * (founders + 1) // 2, samples) if samples else 1
        batch_ranges = [(s0, min(s0 + s_batch, samples)) for s0 in range(0, samples, s_batch)] if samples else [(0, 0)]
        dosages = None
    else:
        targets_arr = np.empty(0, np.int64)
        haps_t = None
        batch_ranges = [(0, samples)]
        dosages = _pricing_dosages(haps)

    def _build_chunk_request(lo: int, hi: int, active: list[int]):
        requested = np.zeros((hi - lo, pairs), dtype=bool)
        group_cuts = []
        for g in active:
            a = max(lo, lo_list[g])
            b = min(hi, hi_list[g] + 1)
            rel = np.arange(a, b, dtype=np.int64)
            inside = allowed[rel] & (runs[rel] == runs[centres[g]])
            valid = rel[inside]
            if len(valid):
                rel_idx = valid - lo
                p = int(pair_numbers[g])
                requested[rel_idx, p] = True
                group_cuts.append((g, rel_idx, p))
        return requested, group_cuts

    # One packed accumulator per cut in each coarse bracket. Adjacent brackets
    # can share a cut, priced just once per batch through the request grid.
    # Anonymous stage scratch bounds residency on large grids without restarting
    # either chromosome recurrence. Direct in-memory callers supply no spill.
    widths = np.maximum(0, np.asarray(hi_list) - np.asarray(lo_list) + 1)
    group_offsets = np.concatenate(([0], np.cumsum(widths, dtype=np.int64)))
    shape = (int(group_offsets[-1]), 2)
    spilled = scratch is not None and 16 * shape[0] > _REFINE_ACC_BUDGET_BYTES
    acc = scratch[0](shape, np.float64) if spilled else np.empty(shape, np.float64)
    peaks = np.full(len(centres), -np.inf)
    for batch, (s0, s1) in enumerate(batch_ranges):
        last_batch = batch == len(batch_ranges) - 1
        pricer = _StreamedPricer(haps_t, evidence[s0:s1], kept, hazards, targets_arr) if use_streamed else None
        for c_idx, (lo, hi, active) in enumerate(_iter_active_chunks()):
            requested, group_cuts = _build_chunk_request(lo, hi, active)
            counts = np.count_nonzero(requested, axis=1)
            cuts = objective[lo:hi][counts > 0]
            if not len(cuts):
                continue
            offsets = np.r_[0, np.cumsum(counts[counts > 0], dtype=np.int64)]
            req_trials = np.flatnonzero(requested) % pairs
            if pricer is not None:
                total, strongest = pricer.price_chunk(c_idx, cuts, offsets, req_trials)
            else:
                total, strongest = _price_requests(
                    dosages, founders, evidence, kept, hazards, cuts, offsets, req_trials,
                )
            lookup = np.empty(requested.shape, np.int64)
            lookup[requested] = np.arange(len(req_trials), dtype=np.int64)
            for g, rel_idx, p in group_cuts:
                trial = lookup[rel_idx, p]
                dest = int(group_offsets[g]) + lo - lo_list[g] + rel_idx
                if batch == 0:
                    acc[dest, 0] = total[trial]
                    acc[dest, 1] = strongest[trial]
                else:
                    acc[dest, 0] += total[trial]
                    acc[dest, 1] = np.maximum(acc[dest, 1], strongest[trial])
                if last_batch:
                    gains = acc[dest, 0]
                    deletion = gains - acc[dest, 1]
                    passed = (gains > floor) & (deletion > floor)
                    if np.any(passed):
                        peaks[g] = max(peaks[g], float(gains[passed].max()))
                if spilled:
                    scratch[1](acc[dest[0] : dest[-1] + 1])
        del pricer

    pa, pb = exchange_pairs(founders)
    m_sites = len(objective)
    haps_kept: np.ndarray | None = None
    digest_cache: dict[tuple[int, int, int], bytes] = {}

    def _lazy_digest(a_i: int, b_i: int, c_i: int) -> bytes:
        nonlocal haps_kept
        key = (a_i, b_i, c_i)
        hit = digest_cache.get(key)
        if hit is not None:
            return hit
        if haps_kept is None:
            haps_kept = np.ascontiguousarray(np.where(haps[:, objective] >= 0, haps[:, objective], -1), dtype=np.int8)
        hit = _pair_swap_mirror_digest(haps_kept, a_i, b_i, c_i)
        digest_cache[key] = hit
        return hit

    # At most two cuts are closest to a plateau midpoint. Determine the
    # preferred plateau's endpoints first, then select in bounded windows.
    # Small brackets keep their one window of ties between the two steps.
    scan = max(1, _REFINE_ACC_BUDGET_BYTES // 128)

    def _ties_in_group(buffer, g, threshold):
        for left in range(max(1, lo_list[g]), min(m_sites, hi_list[g] + 1), scan):
            right = min(m_sites, hi_list[g] + 1, left + scan)
            base = int(group_offsets[g]) + left - lo_list[g]
            window = buffer[base : base + right - left]
            # Unrequested positions have no accumulated value.
            eligible = allowed[left:right] & (runs[left:right] == runs[centres[g]])
            rel = np.flatnonzero(eligible)
            values = window[rel, 0]
            keep = (values >= threshold) & (values > floor) & (values - window[rel, 1] > floor)
            if spilled:
                scratch[1](window)
            yield rel[keep] + left

    winners = []
    for g in np.flatnonzero(np.isfinite(peaks)):
        pair = int(pair_numbers[g])
        a, b = int(pa[pair]), int(pb[pair])
        peak = float(peaks[g])
        threshold = peak - ties.quantum("refine_F", max(abs(f_before), abs(f_before + peak)))
        boundary = False
        leftmost, rightmost = m_sites, -1
        for tied in _ties_in_group(acc, g, threshold):
            if is_block_start is not None:
                on_boundary = tied[is_block_start[tied]]
                if len(on_boundary) and not boundary:
                    leftmost, rightmost = m_sites, -1
                    boundary = True
                if boundary:
                    tied = on_boundary
            if len(tied):
                leftmost, rightmost = min(leftmost, int(tied[0])), max(rightmost, int(tied[-1]))
        mid2 = leftmost + rightmost
        best_dist = (m_sites * 2, m_sites * 2)
        best_pool: list[int] = []
        windows = (tied,) if widths[g] <= scan else _ties_in_group(acc, g, threshold)
        for tied in windows:
            if boundary:
                tied = tied[is_block_start[tied]]
            if len(tied):
                distances = np.abs(2 * tied - mid2)
                for cut in tied[distances == distances.min()]:
                    dist = (abs(2 * int(cut) - mid2), abs(2 * int(cut) - m_sites))
                    if dist < best_dist:
                        best_dist, best_pool = dist, [int(cut)]
                    elif dist == best_dist:
                        best_pool.append(int(cut))
        cut_idx = best_pool[0] if len(best_pool) == 1 else min(best_pool, key=lambda cut: _lazy_digest(a, b, cut))
        pos = int(group_offsets[g]) + cut_idx - lo_list[g]
        val, max_contribution = acc[pos]
        if spilled:
            scratch[1](acc[pos : pos + 1])
        winners.append((a, b, int(objective[cut_idx]), float(val), float(val - max_contribution), boundary, cut_idx))
    del acc

    if not winners:
        return []
    win_gains = [item[3] for item in winners]
    short_scale = max(max(abs(f_before), abs(f_before + v)) for v in win_gains)
    short_q = ties.quantum("refine_F", short_scale)
    cls_res = ties.tie_classes(win_gains, short_q, descending=True)

    buckets: dict[tuple[int, float, int, int], list[int]] = {}
    for idx, (_, _, _, gain_v, _, is_bnd, cut_idx) in enumerate(winners):
        c_id = int(cls_res.classes[idx])
        wide = float(cls_res.spans[c_id]) > ties.WIDE_CLASS_QUANTA * short_q
        prefix = (c_id, -gain_v if wide else 0.0, 0 if is_bnd else 1, abs(2 * cut_idx - m_sites))
        buckets.setdefault(prefix, []).append(idx)

    limit = SITE_EXCHANGE_SHORTLIST_PER_FOUNDER * founders
    ordered: list[int] = []
    for prefix in sorted(buckets):
        idxs = buckets[prefix]
        if len(idxs) > 1:
            idxs = sorted(idxs, key=lambda i: _lazy_digest(winners[i][0], winners[i][1], winners[i][6]))
        need = limit - len(ordered)
        ordered.extend(idxs[:need])
        if len(ordered) >= limit:
            break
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
    scratch=None,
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
        scratch=scratch,
    )
    return offered, skipped_family, skipped_capacity


@kernel(
    overloads=(
        "i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1], i64[2], i64[1]*3, "
        "i64[1]*2, f64[1], f64[3], i64[2], f64[3], i64[2]*2, f64[3]"
    ),
    parallel=True,
    nogil=True,
    cache=True,
)
def _inc_site_init_batch(
    haps_t, evidence, kept, hazards, physical, index, pa, pb, all_pairs,
    first_info, last_info, sample_base, fwd_coarse, fwd_site, bwd_coarse, bwd_info_site, bwd_prev_site,
    per_sample_gains,
):
    """Initialize cached coarse-grid forward/backward vectors and per-sample pair gains in one pass."""
    sites, founders = haps_t.shape
    samples = evidence.shape[0]
    founders_f = float(founders)
    states = founders * (founders + 1) // 2
    for s in prange(samples):
        last_f = sites - 1
        while last_f >= 0 and not informative_at(evidence, kept, s, last_f):
            last_f -= 1
        last_info[s] = last_f
        if last_f < 0:
            first_info[s] = sites
            sample_base[s] = 0.0
            continue
        first_f = np.int64(0)
        while first_f < last_f and not informative_at(evidence, kept, s, first_f):
            first_f += 1
        first_info[s] = first_f
        if first_f == last_f:
            sample_base[s] = 0.0
            continue
        lo = np.searchsorted(physical, first_f, side="right")
        hi = np.searchsorted(physical, last_f, side="right")
        if lo >= hi:
            sample_base[s] = 0.0
            continue
        maxima = np.empty(founders, np.float64)
        terms = np.empty(7, np.float64)
        hf = np.empty(founders, np.int16)
        row = np.zeros(states, np.float64)
        b_shift = 0.0
        b_shift_lo = 0.0
        f = last_f
        cut = hi - 1
        while cut >= lo:
            _site_terms(evidence[s, f], terms)
            _emit_haps_row_mod(row, haps_t, f, terms, hf, founders, -1, np.int16(0))
            p = _prev_info_site(evidence, kept, s, f, first_f)
            if cut >= lo and physical[cut] > p:
                mx = row[0]
                for q in range(1, states):
                    if row[q] > mx:
                        mx = row[q]
                if mx != 0.0 and np.isfinite(mx):
                    for q in range(states):
                        row[q] -= mx
                    b_shift += mx
                while cut >= lo and physical[cut] > p:
                    bwd_info_site[s, cut] = f
                    bwd_prev_site[s, cut] = p
                    for q in range(states):
                        bwd_coarse[s, cut, q] = row[q]
                    if cut == lo:
                        b_shift_lo = b_shift
                    cut -= 1
            if cut < lo:
                break
            transition(row, _gap_hazard_cost(hazards, np.int64(p), np.int64(f), founders_f), maxima)
            f = p

        f_row = np.zeros(states, np.float64)
        f_shift = 0.0
        joint = np.empty(states, np.float64)
        top = np.empty((founders, 3), np.int64)
        fs = first_f
        base_set = False
        for cut in range(lo, hi):
            cut_site = physical[cut]
            while fs < cut_site:
                _site_terms(evidence[s, fs], terms)
                _emit_haps_row_mod(f_row, haps_t, fs, terms, hf, founders, -1, np.int16(0))
                nxt = fs + 1
                mass = hazards[nxt]
                while not informative_at(evidence, kept, s, nxt):
                    nxt += 1
                    mass += hazards[nxt]
                if nxt - fs > _LOCAL_PROBE:
                    transition(f_row, _gap_hazard_cost(hazards, np.int64(fs), np.int64(nxt), founders_f), maxima)
                else:
                    transition(f_row, np.float64(gap_cost(mass, founders_f)), maxima)
                fs = nxt
            mx = f_row[0]
            for q in range(1, states):
                if f_row[q] > mx:
                    mx = f_row[q]
            if mx != 0.0 and np.isfinite(mx):
                for q in range(states):
                    f_row[q] -= mx
                f_shift += mx
            fwd_site[s, cut] = fs
            for q in range(states):
                fwd_coarse[s, cut, q] = f_row[q]
            base_val = _price_cut_inplace(
                f_row, bwd_coarse[s, cut], index, pa, pb, all_pairs, per_sample_gains[s, cut], joint, top
            )
            if not base_set and np.isfinite(base_val):
                sample_base[s] = base_val + f_shift + b_shift_lo
                base_set = True
        if not base_set:
            sample_base[s] = 0.0


@kernel(
    overloads=(
        "i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1], i64[2], i64[1]*3, "
        "i64*3, i64[1]*4, i64[1]*2, f64[3], i64[2], f64[3], i64[2]*2, f64[3], b[2]*2"
    ),
    parallel=True,
    nogil=True,
    cache=True,
)
def _inc_site_update_batch(
    haps_t, evidence, kept, hazards, physical, index, pa, pb, all_pairs,
    cut_c, g_ge, g_gt, st_a, st_b, pr_a, pr_b,
    first_info, last_info, fwd_coarse, fwd_site, bwd_coarse, bwd_info_site, bwd_prev_site,
    per_sample_gains, fwd_dirty, bwd_dirty,
):
    """Exact max-normalised coalescing incremental update after swapping two founder rows at physical site ``cut_c``."""
    founders = haps_t.shape[1]
    samples = evidence.shape[0]
    founders_f = float(founders)
    states = founders * (founders + 1) // 2
    n_st_swaps = len(st_a)
    n_pr_swaps = len(pr_a)
    for s in prange(samples):
        first_f = first_info[s]
        last_f = last_info[s]
        if last_f <= first_f or cut_c > last_f:
            continue
        lo = np.searchsorted(physical, first_f, side="right")
        hi = np.searchsorted(physical, last_f, side="right")
        if lo >= hi:
            continue

        # 1. Permute unchanged label-swapped suffix arrays in-place (O(K) swaps per cut; preserves max==0).
        b_lo = lo if lo > g_ge else g_ge
        for g in range(b_lo, hi):
            for t in range(n_st_swaps):
                ia = st_a[t]
                ib = st_b[t]
                tmp = bwd_coarse[s, g, ia]
                bwd_coarse[s, g, ia] = bwd_coarse[s, g, ib]
                bwd_coarse[s, g, ib] = tmp
        f_lo = lo if lo > g_gt else g_gt
        for g in range(f_lo, hi):
            for t in range(n_st_swaps):
                ia = st_a[t]
                ib = st_b[t]
                tmp = fwd_coarse[s, g, ia]
                fwd_coarse[s, g, ia] = fwd_coarse[s, g, ib]
                fwd_coarse[s, g, ib] = tmp
            for t in range(n_pr_swaps):
                ia = pr_a[t]
                ib = pr_b[t]
                tmp = per_sample_gains[s, g, ia]
                per_sample_gains[s, g, ia] = per_sample_gains[s, g, ib]
                per_sample_gains[s, g, ib] = tmp
        if g_ge < g_gt and lo <= g_ge < hi:
            bwd_dirty[s, g_ge] = True

        maxima = np.empty(founders, np.float64)
        terms = np.empty(7, np.float64)
        hf = np.empty(founders, np.int16)

        # 2. Backward coalescing propagation (shift-invariant via max==0 normalisation) for cuts strictly left of cut_c.
        b_hi = hi if hi < g_ge else g_ge
        if lo < b_hi:
            row = np.zeros(states, np.float64)
            if g_ge < hi and bwd_info_site[s, g_ge] >= 0:
                f = bwd_info_site[s, g_ge]
                p = bwd_prev_site[s, g_ge]
                for q in range(states):
                    row[q] = bwd_coarse[s, g_ge, q]
                cut = b_hi - 1
                while cut >= lo and physical[cut] > p:
                    same = True
                    for q in range(states):
                        old_v = bwd_coarse[s, cut, q]
                        if abs(row[q] - old_v) > 1e-12 * (1.0 + abs(old_v)):
                            same = False
                            break
                    if same and f < cut_c:
                        cut = lo - 1
                        break
                    if not same:
                        for q in range(states):
                            bwd_coarse[s, cut, q] = row[q]
                        bwd_dirty[s, cut] = True
                    cut -= 1
                if cut >= lo:
                    transition(row, _gap_hazard_cost(hazards, np.int64(p), np.int64(f), founders_f), maxima)
                    f = p
            else:
                f = last_f
                cut = b_hi - 1
            while cut >= lo:
                _site_terms(evidence[s, f], terms)
                _emit_haps_row_mod(row, haps_t, f, terms, hf, founders, -1, np.int16(0))
                p = _prev_info_site(evidence, kept, s, f, first_f)
                coalesced = False
                if cut >= lo and physical[cut] > p:
                    mx = row[0]
                    for q in range(1, states):
                        if row[q] > mx:
                            mx = row[q]
                    if mx != 0.0 and np.isfinite(mx):
                        for q in range(states):
                            row[q] -= mx
                    while cut >= lo and physical[cut] > p:
                        same = True
                        for q in range(states):
                            old_v = bwd_coarse[s, cut, q]
                            if abs(row[q] - old_v) > 1e-12 * (1.0 + abs(old_v)):
                                same = False
                                break
                        if same and f < cut_c:
                            coalesced = True
                            break
                        if not same:
                            for q in range(states):
                                bwd_coarse[s, cut, q] = row[q]
                            bwd_dirty[s, cut] = True
                        cut -= 1
                if coalesced or cut < lo:
                    break
                transition(row, _gap_hazard_cost(hazards, np.int64(p), np.int64(f), founders_f), maxima)
                f = p

        # 3. Forward coalescing propagation (shift-invariant via max==0 normalisation) for cuts strictly right of cut_c.
        if f_lo < hi:
            f_row = np.zeros(states, np.float64)
            g_start = g_gt - 1
            if g_start >= lo and fwd_site[s, g_start] >= 0:
                fs = fwd_site[s, g_start]
                for q in range(states):
                    f_row[q] = fwd_coarse[s, g_start, q]
            else:
                fs = first_f
            for cut in range(f_lo, hi):
                cut_site = physical[cut]
                while fs < cut_site:
                    _site_terms(evidence[s, fs], terms)
                    _emit_haps_row_mod(f_row, haps_t, fs, terms, hf, founders, -1, np.int16(0))
                    nxt = fs + 1
                    mass = hazards[nxt]
                    while not informative_at(evidence, kept, s, nxt):
                        nxt += 1
                        mass += hazards[nxt]
                    if nxt - fs > _LOCAL_PROBE:
                        transition(f_row, _gap_hazard_cost(hazards, np.int64(fs), np.int64(nxt), founders_f), maxima)
                    else:
                        transition(f_row, np.float64(gap_cost(mass, founders_f)), maxima)
                    fs = nxt
                mx = f_row[0]
                for q in range(1, states):
                    if f_row[q] > mx:
                        mx = f_row[q]
                if mx != 0.0 and np.isfinite(mx):
                    for q in range(states):
                        f_row[q] -= mx
                same = True
                for q in range(states):
                    old_v = fwd_coarse[s, cut, q]
                    if abs(f_row[q] - old_v) > 1e-12 * (1.0 + abs(old_v)):
                        same = False
                        break
                if same:
                    break
                for q in range(states):
                    fwd_coarse[s, cut, q] = f_row[q]
                fwd_dirty[s, cut] = True

        # 4. Re-price ONLY dirty coarse cuts for this sample.
        joint = np.empty(states, np.float64)
        top = np.empty((founders, 3), np.int64)
        for g in range(lo, hi):
            if fwd_dirty[s, g] or bwd_dirty[s, g]:
                _price_cut_inplace(
                    fwd_coarse[s, g], bwd_coarse[s, g], index, pa, pb, all_pairs,
                    per_sample_gains[s, g], joint, top,
                )


@kernel(overloads="f64[3], b[1], f64[2], f64[2]", parallel=True, nogil=True, cache=True)
def _inc_reduce_cuts(per_sample_gains, cut_dirty, total, strongest):
    """Reduce sum and max across samples for coarse cuts flagged in ``cut_dirty``."""
    samples, n_cuts, pairs = per_sample_gains.shape
    for g in prange(n_cuts):
        if not cut_dirty[g]:
            continue
        for p in range(pairs):
            acc = 0.0
            hi_g = -np.inf
            for s in range(samples):
                v = per_sample_gains[s, g, p]
                acc += v
                if v > hi_g:
                    hi_g = v
            total[g, p] = acc
            strongest[g, p] = hi_g if samples > 0 else 0.0


@kernel(
    overloads=(
        "i16[2]:ro, f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1], i64[1], i64*2, i64[1], "
        "i64[2], i64[1]*2, i64[1]*2, f64[3], i64[2], f64[3], i64[2]*2, f64[3]"
    ),
    parallel=True,
    nogil=True,
    cache=True,
)
def _inc_refine_bracket_multi(
    haps_t, evidence, kept, hazards, b_cuts, pair_ids, lo_c, hi_c, sample_ids,
    index, pa, pb, first_info, last_info, fwd_coarse, fwd_site, bwd_coarse, bwd_info_site, bwd_prev_site,
    out_per_sample,
):
    """Price ``pair_ids`` simultaneously across a shared fine bracket ``b_cuts`` for ``sample_ids``."""
    founders = haps_t.shape[1]
    founders_f = float(founders)
    states = founders * (founders + 1) // 2
    n_cuts = len(b_cuts)
    n_sel = len(sample_ids)
    n_pairs = len(pair_ids)
    n_coarse = fwd_site.shape[1]
    for idx in prange(n_sel):
        s = sample_ids[idx]
        for pi in range(n_pairs):
            for k in range(n_cuts):
                out_per_sample[pi, idx, k] = 0.0
        first_f = first_info[s]
        last_f = last_info[s]
        if last_f <= first_f:
            continue
        lo_k = np.searchsorted(b_cuts, first_f, side="right")
        hi_k = np.searchsorted(b_cuts, last_f, side="right")
        if lo_k >= hi_k:
            continue

        backward = np.empty((hi_k - lo_k, states), np.float64)
        row = np.zeros(states, np.float64)
        maxima = np.empty(founders, np.float64)
        terms = np.empty(7, np.float64)
        hf = np.empty(founders, np.int16)

        cut = hi_k - 1
        if 0 <= hi_c < n_coarse and bwd_info_site[s, hi_c] >= 0:
            f = bwd_info_site[s, hi_c]
            p = bwd_prev_site[s, hi_c]
            for q in range(states):
                row[q] = bwd_coarse[s, hi_c, q]
            while cut >= lo_k and b_cuts[cut] > p:
                for q in range(states):
                    backward[cut - lo_k, q] = row[q]
                cut -= 1
            if cut >= lo_k:
                transition(row, _gap_hazard_cost(hazards, np.int64(p), np.int64(f), founders_f), maxima)
                f = p
        else:
            f = last_f

        while cut >= lo_k:
            _site_terms(evidence[s, f], terms)
            _emit_haps_row_mod(row, haps_t, f, terms, hf, founders, -1, np.int16(0))
            p = _prev_info_site(evidence, kept, s, f, first_f)
            while cut >= lo_k and b_cuts[cut] > p:
                for q in range(states):
                    backward[cut - lo_k, q] = row[q]
                cut -= 1
            if cut < lo_k:
                break
            transition(row, _gap_hazard_cost(hazards, np.int64(p), np.int64(f), founders_f), maxima)
            f = p

        f_row = np.zeros(states, np.float64)
        if 0 <= lo_c < n_coarse and fwd_site[s, lo_c] >= 0:
            fs = fwd_site[s, lo_c]
            for q in range(states):
                f_row[q] = fwd_coarse[s, lo_c, q]
        else:
            fs = first_f

        joint = np.empty(states, np.float64)
        top = np.empty((founders, 3), np.int64)
        gain_arr = np.empty(n_pairs, np.float64)
        for k in range(lo_k, hi_k):
            cut_site = b_cuts[k]
            while fs < cut_site:
                _site_terms(evidence[s, fs], terms)
                _emit_haps_row_mod(f_row, haps_t, fs, terms, hf, founders, -1, np.int16(0))
                nxt = fs + 1
                mass = hazards[nxt]
                while not informative_at(evidence, kept, s, nxt):
                    nxt += 1
                    mass += hazards[nxt]
                if nxt - fs > _LOCAL_PROBE:
                    transition(f_row, _gap_hazard_cost(hazards, np.int64(fs), np.int64(nxt), founders_f), maxima)
                else:
                    transition(f_row, np.float64(gap_cost(mass, founders_f)), maxima)
                fs = nxt
            _price_cut_inplace(f_row, backward[k - lo_k], index, pa, pb, pair_ids, gain_arr, joint, top)
            for pi in range(n_pairs):
                out_per_sample[pi, idx, k] = gain_arr[pi]


class _IncrementalSitePricer:
    """Exact coalescing incremental site-exchange pricer across multi-round passes (O(dirty_samples) per commit)."""

    def __init__(self, haps, evidence, kept, hazards, *, reset_rate: float = DEFAULT_RESET_RATE):
        self.evidence = frozen(evidence, np.float32)
        self.kept = frozen(kept, np.bool_)
        self.hazards = frozen(hazards, np.float64)
        self.founders = int(len(haps))
        self.samples = int(self.evidence.shape[0])
        self.states = self.founders * (self.founders + 1) // 2
        self.pairs = self.founders * (self.founders - 1) // 2
        self.objective = np.flatnonzero(self.kept)
        self.m_sites = len(self.objective)
        self.coarse_obj = site_exchange_coarse_grid(self.kept, self.hazards, reset_rate=reset_rate)
        self.n_coarse = len(self.coarse_obj)
        self.physical = (
            np.ascontiguousarray(self.objective[self.coarse_obj], np.int64)
            if self.n_coarse
            else np.empty(0, np.int64)
        )
        self.coarse_idx_of_obj = {int(c): i for i, c in enumerate(self.coarse_obj.tolist())}
        self.index = pair_index(self.founders)
        self.pa, self.pb = exchange_pairs(self.founders)
        self.all_pairs = np.arange(self.pairs, dtype=np.int64)
        self.pair_of = np.full((self.founders, self.founders), -1, np.int64)
        for p_idx in range(self.pairs):
            a_p, b_p = int(self.pa[p_idx]), int(self.pb[p_idx])
            self.pair_of[a_p, b_p] = p_idx
            self.pair_of[b_p, a_p] = p_idx
        self.haps_t = np.ascontiguousarray(np.asarray(haps, np.int16).T)
        self.first_info = np.empty(self.samples, np.int64)
        self.last_info = np.empty(self.samples, np.int64)
        self.sample_base = np.zeros(self.samples, np.float64)
        self.fwd_coarse = np.empty((self.samples, self.n_coarse, self.states), np.float64)
        self.fwd_site = np.full((self.samples, self.n_coarse), -1, np.int64)
        self.bwd_coarse = np.empty((self.samples, self.n_coarse, self.states), np.float64)
        self.bwd_info_site = np.full((self.samples, self.n_coarse), -1, np.int64)
        self.bwd_prev_site = np.full((self.samples, self.n_coarse), -1, np.int64)
        self.per_sample_gains = np.zeros((self.samples, self.n_coarse, self.pairs), np.float64)
        self.total = np.zeros((self.n_coarse, self.pairs), np.float64)
        self.strongest = np.zeros((self.n_coarse, self.pairs), np.float64)
        self.fwd_dirty = np.zeros((self.samples, self.n_coarse), np.bool_)
        self.bwd_dirty = np.zeros((self.samples, self.n_coarse), np.bool_)
        self._all_samples = np.arange(self.samples, dtype=np.int64)
        # Bracket cache: (lo_obj, hi_obj, pair_id) -> [per_sample_arr, dirty_mask_bool_S]
        self._bracket_cache: dict[tuple[int, int, int], list[Any]] = {}
        self._bracket_bytes = 0
        self.last_winner_deltas: dict[tuple[int, int, int], np.ndarray] = {}
        if self.n_coarse and self.samples and self.pairs:
            _inc_site_init_batch(
                frozen(self.haps_t, np.int16), self.evidence, self.kept, self.hazards, self.physical,
                self.index, self.pa, self.pb, self.all_pairs,
                self.first_info, self.last_info, self.sample_base,
                self.fwd_coarse, self.fwd_site, self.bwd_coarse, self.bwd_info_site, self.bwd_prev_site,
                self.per_sample_gains,
            )
            _inc_reduce_cuts(
                self.per_sample_gains, np.ones(self.n_coarse, np.bool_), self.total, self.strongest
            )

    @staticmethod
    def fits_memory(founders: int, samples: int, kept: np.ndarray, hazards: np.ndarray, reset_rate: float) -> bool:
        if founders < 2 or samples <= 0:
            return False
        n_coarse = len(site_exchange_coarse_grid(kept, hazards, reset_rate=reset_rate))
        if n_coarse == 0:
            return False
        states = founders * (founders + 1) // 2
        pairs = founders * (founders - 1) // 2
        return samples * n_coarse * (2 * states + pairs) * 8 <= _INCREMENTAL_PRICER_BYTES

    def apply_swap(self, a: int, b: int, site: int, per_sample_delta: np.ndarray | None = None) -> None:
        """Update cached forward/backward coarse vectors, coarse gains, and bracket cache after swapping (a, b) at site."""
        if not self.n_coarse or not self.samples or not self.pairs:
            return
        a, b, cut_c = int(a), int(b), int(site)
        if a > b:
            a, b = b, a
        if per_sample_delta is not None:
            self.sample_base += per_sample_delta
        # Swap columns a and b of haps_t on [cut_c, L).
        tmp_col = self.haps_t[cut_c:, a].copy()
        self.haps_t[cut_c:, a] = self.haps_t[cut_c:, b]
        self.haps_t[cut_c:, b] = tmp_col

        st_a_l = [int(self.index[a, a])]
        st_b_l = [int(self.index[b, b])]
        pr_a_l: list[int] = []
        pr_b_l: list[int] = []
        for x in range(self.founders):
            if x != a and x != b:
                st_a_l.append(int(self.index[a, x]))
                st_b_l.append(int(self.index[b, x]))
                pr_a_l.append(int(self.pair_of[a, x]))
                pr_b_l.append(int(self.pair_of[b, x]))
        st_a = np.asarray(st_a_l, np.int64)
        st_b = np.asarray(st_b_l, np.int64)
        pr_a = np.asarray(pr_a_l, np.int64)
        pr_b = np.asarray(pr_b_l, np.int64)

        g_ge = int(np.searchsorted(self.physical, cut_c, side="left"))
        g_gt = int(np.searchsorted(self.physical, cut_c, side="right"))
        self.fwd_dirty.fill(False)
        self.bwd_dirty.fill(False)
        _inc_site_update_batch(
            frozen(self.haps_t, np.int16), self.evidence, self.kept, self.hazards, self.physical,
            self.index, self.pa, self.pb, self.all_pairs,
            cut_c, g_ge, g_gt, st_a, st_b, pr_a, pr_b,
            self.first_info, self.last_info,
            self.fwd_coarse, self.fwd_site, self.bwd_coarse, self.bwd_info_site, self.bwd_prev_site,
            self.per_sample_gains, self.fwd_dirty, self.bwd_dirty,
        )
        # Permute total/strongest for cuts > cut_c, then re-reduce only cuts with dirty samples.
        if g_gt < self.n_coarse and len(pr_a):
            t_tmp = self.total[g_gt:, pr_a].copy()
            self.total[g_gt:, pr_a] = self.total[g_gt:, pr_b]
            self.total[g_gt:, pr_b] = t_tmp
            s_tmp = self.strongest[g_gt:, pr_a].copy()
            self.strongest[g_gt:, pr_a] = self.strongest[g_gt:, pr_b]
            self.strongest[g_gt:, pr_b] = s_tmp
        cut_dirty = np.any(self.fwd_dirty | self.bwd_dirty, axis=0)
        if np.any(cut_dirty):
            _inc_reduce_cuts(self.per_sample_gains, cut_dirty, self.total, self.strongest)

        # Update bracket cache: drop brackets touching cut_c, remap pairs right of cut_c, mark dirty samples.
        if self._bracket_cache:
            pair_map = np.arange(self.pairs, dtype=np.int64)
            if len(pr_a):
                pair_map[pr_a] = pr_b
                pair_map[pr_b] = pr_a
            next_cache: dict[tuple[int, int, int], list[Any]] = {}
            next_bytes = 0
            for (lo_obj, hi_obj, p_id), entry in self._bracket_cache.items():
                p_lo = int(self.objective[lo_obj])
                p_hi = int(self.objective[hi_obj])
                if p_lo <= cut_c <= p_hi:
                    continue
                if p_lo > cut_c:
                    lo_c = self.coarse_idx_of_obj.get(lo_obj, -1)
                    if lo_c >= 0:
                        entry[1] |= self.fwd_dirty[:, lo_c]
                    else:
                        continue
                    new_key = (lo_obj, hi_obj, int(pair_map[p_id]))
                else:
                    hi_c = self.coarse_idx_of_obj.get(hi_obj, self.n_coarse)
                    if hi_c < self.n_coarse:
                        entry[1] |= self.bwd_dirty[:, hi_c]
                    else:
                        continue
                    new_key = (lo_obj, hi_obj, p_id)
                next_cache[new_key] = entry
                next_bytes += entry[0].nbytes
            self._bracket_cache = next_cache
            self._bracket_bytes = next_bytes

    def candidates(
        self,
        haps,
        family_allowed,
        capacity_allowed,
        *,
        is_block_start=None,
    ):
        """Shortlist refined site-exchange candidates using cached coarse grids and per-bracket dirty updates."""
        if not self.n_coarse or self.founders < 2:
            return [], 0, 0
        f_base = float(self.sample_base.sum())
        floor = float(ACCEPTANCE_GAIN_FLOOR)
        passing = (self.total > floor) & (self.total - self.strongest > floor)
        family_obj = family_allowed[self.objective]
        capacity_obj = capacity_allowed[self.objective]
        skipped_family = int(np.count_nonzero(passing[~family_obj[self.coarse_obj]]))
        skipped_capacity = int(np.count_nonzero(passing[~capacity_obj[self.coarse_obj]]))
        allowed = family_obj & capacity_obj
        passing = passing & allowed[self.coarse_obj, None]

        runs = np.cumsum(~allowed)
        separated = np.diff(runs[self.coarse_obj]) != 0
        bracket_lo = np.empty(self.n_coarse, dtype=np.int64)
        bracket_hi = np.empty(self.n_coarse, dtype=np.int64)
        bracket_lo[0] = 1
        if self.n_coarse > 1:
            bracket_lo[1:] = self.coarse_obj[:-1]
            bracket_hi[:-1] = self.coarse_obj[1:]
        bracket_hi[-1] = self.m_sites - 1

        groups_list = []
        for pair in range(self.pairs):
            good = passing[:, pair]
            if not np.any(good):
                continue
            starts = np.flatnonzero(good & np.r_[True, separated | ~good[:-1]])
            stops = np.flatnonzero(good & np.r_[separated | ~good[1:], True]) + 1
            for left, right in zip(starts, stops, strict=True):
                run_vals = self.total[left:right, pair]
                peak_val = float(np.max(run_vals))
                peak_tol = ties.quantum("refine_F", max(abs(f_base), abs(f_base + peak_val)))
                tied_peaks = np.flatnonzero(run_vals >= peak_val - peak_tol)
                first_peak = int(left + tied_peaks[0])
                last_peak = int(left + tied_peaks[-1])
                mid_peak = int(left + tied_peaks[len(tied_peaks) // 2])
                groups_list.append((
                    int(self.coarse_obj[mid_peak]),
                    int(bracket_lo[first_peak]),
                    int(bracket_hi[last_peak]),
                    pair,
                ))
        if not groups_list:
            return [], skipped_family, skipped_capacity

        groups_list.sort(key=lambda item: (item[0], item[3]))
        if is_block_start is None:
            block_start_obj = None
        else:
            block_of = np.cumsum(np.asarray(is_block_start, dtype=np.bool_), dtype=np.int64)
            obj_blocks = block_of[self.objective]
            block_start_obj = np.zeros(self.m_sites, dtype=np.bool_)
            if self.m_sites > 1:
                block_start_obj[1:] = obj_blocks[1:] != obj_blocks[:-1]

        haps_t_ro = frozen(self.haps_t, np.int16)
        haps_kept_cache: np.ndarray | None = None
        digest_cache: dict[tuple[int, int, int], bytes] = {}

        def _lazy_digest(a_i: int, b_i: int, obj_cut: int) -> bytes:
            nonlocal haps_kept_cache
            key = (a_i, b_i, obj_cut)
            hit = digest_cache.get(key)
            if hit is not None:
                return hit
            if haps_kept_cache is None:
                haps_kept_cache = np.ascontiguousarray(
                    np.where(haps[:, self.objective] >= 0, haps[:, self.objective], -1), dtype=np.int8
                )
            hit = _pair_swap_mirror_digest(haps_kept_cache, a_i, b_i, obj_cut)
            digest_cache[key] = hit
            return hit

        self.last_winner_deltas.clear()
        # Group bracket evaluations sharing (lo_obj, hi_obj, sample_subset) so one forward+backward DP prices all pairs.
        resolved_arrays: dict[tuple[int, int, int], np.ndarray] = {}
        pending_batches: dict[tuple[int, int, bytes | None], tuple[np.ndarray, list[tuple[tuple[int, int, int], int, bool]]]] = {}
        for _, lo_obj, hi_obj, p_id in groups_list:
            key = (lo_obj, hi_obj, p_id)
            if key in resolved_arrays:
                continue
            cached = self._bracket_cache.get(key)
            if cached is None:
                width = hi_obj - lo_obj + 1
                ps_arr = np.zeros((self.samples, width), np.float64)
                resolved_arrays[key] = ps_arr
                bkey = (lo_obj, hi_obj, None)
                entry_b = pending_batches.get(bkey)
                if entry_b is None:
                    pending_batches[bkey] = (self._all_samples, [(key, p_id, True)])
                else:
                    entry_b[1].append((key, p_id, True))
            else:
                ps_arr, dirty_mask = cached
                resolved_arrays[key] = ps_arr
                if np.any(dirty_mask):
                    d_bytes = dirty_mask.tobytes()
                    bkey = (lo_obj, hi_obj, d_bytes)
                    entry_b = pending_batches.get(bkey)
                    if entry_b is None:
                        pending_batches[bkey] = (np.flatnonzero(dirty_mask).astype(np.int64), [(key, p_id, False)])
                    else:
                        entry_b[1].append((key, p_id, False))
                    dirty_mask.fill(False)

        for (lo_obj, hi_obj, d_bytes), (sample_ids, items) in pending_batches.items():
            width = hi_obj - lo_obj + 1
            b_cuts = np.ascontiguousarray(self.objective[lo_obj : hi_obj + 1], np.int64)
            lo_c = self.coarse_idx_of_obj.get(lo_obj, -1)
            hi_c = self.coarse_idx_of_obj.get(hi_obj, self.n_coarse)
            pair_ids = np.asarray([it[1] for it in items], np.int64)
            buf = np.empty((len(items), len(sample_ids), width), np.float64)
            _inc_refine_bracket_multi(
                haps_t_ro, self.evidence, self.kept, self.hazards, b_cuts, pair_ids, lo_c, hi_c,
                sample_ids, self.index, self.pa, self.pb,
                self.first_info, self.last_info, self.fwd_coarse, self.fwd_site,
                self.bwd_coarse, self.bwd_info_site, self.bwd_prev_site, buf,
            )
            is_all = d_bytes is None
            for pi, (key, _, is_new) in enumerate(items):
                ps_arr = resolved_arrays[key]
                if is_all:
                    ps_arr[:, :] = buf[pi]
                    if is_new and self._bracket_bytes + ps_arr.nbytes <= _INCREMENTAL_BRACKET_CACHE_BYTES:
                        self._bracket_cache[key] = [ps_arr, np.zeros(self.samples, np.bool_)]
                        self._bracket_bytes += ps_arr.nbytes
                else:
                    ps_arr[sample_ids, :] = buf[pi]

        winners = []
        for centre, lo_obj, hi_obj, p_id in groups_list:
            width = hi_obj - lo_obj + 1
            ps_arr = resolved_arrays[(lo_obj, hi_obj, p_id)]

            rel = np.arange(lo_obj, hi_obj + 1, dtype=np.int64)
            inside = allowed[rel] & (runs[rel] == runs[centre])
            if not np.any(inside):
                continue
            tot_v = ps_arr.sum(axis=0)
            top_v = ps_arr.max(axis=0) if self.samples > 0 else np.zeros(width, np.float64)
            valid = inside & (tot_v > floor) & (tot_v - top_v > floor)
            if not np.any(valid):
                continue
            best = float(np.max(tot_v[valid]))
            tol = ties.quantum("refine_F", max(abs(f_base), abs(f_base + best)))
            tied_rel = np.flatnonzero(valid & (tot_v >= best - tol))
            tied = lo_obj + tied_rel
            boundary = False
            if block_start_obj is not None:
                on_boundary = tied[block_start_obj[tied]]
                if len(on_boundary):
                    boundary = True
                    tied = on_boundary
            leftmost, rightmost = int(tied[0]), int(tied[-1])
            mid2 = leftmost + rightmost
            distances = np.abs(2 * tied - mid2)
            near = tied[distances == distances.min()]
            best_dist = (self.m_sites * 2, self.m_sites * 2)
            best_pool: list[int] = []
            for cut in near.tolist():
                dist = (abs(2 * cut - mid2), abs(2 * cut - self.m_sites))
                if dist < best_dist:
                    best_dist, best_pool = dist, [cut]
                elif dist == best_dist:
                    best_pool.append(cut)
            a_p, b_p = int(self.pa[p_id]), int(self.pb[p_id])
            cut_idx = best_pool[0] if len(best_pool) == 1 else min(best_pool, key=lambda c: _lazy_digest(a_p, b_p, c))
            pos = cut_idx - lo_obj
            val = float(tot_v[pos])
            max_c = float(top_v[pos])
            phys_site = int(self.objective[cut_idx])
            self.last_winner_deltas[(a_p, b_p, phys_site)] = ps_arr[:, pos].copy()
            winners.append((a_p, b_p, phys_site, val, val - max_c, boundary, cut_idx))

        if not winners:
            return [], skipped_family, skipped_capacity
        win_gains = [item[3] for item in winners]
        short_scale = max(max(abs(f_base), abs(f_base + v)) for v in win_gains)
        short_q = ties.quantum("refine_F", short_scale)
        cls_res = ties.tie_classes(win_gains, short_q, descending=True)
        buckets: dict[tuple[int, float, int, int], list[int]] = {}
        for idx, (_, _, _, gain_v, _, is_bnd, cut_idx) in enumerate(winners):
            c_id = int(cls_res.classes[idx])
            wide = float(cls_res.spans[c_id]) > ties.WIDE_CLASS_QUANTA * short_q
            prefix = (c_id, -gain_v if wide else 0.0, 0 if is_bnd else 1, abs(2 * cut_idx - self.m_sites))
            buckets.setdefault(prefix, []).append(idx)
        limit = SITE_EXCHANGE_SHORTLIST_PER_FOUNDER * self.founders
        ordered: list[int] = []
        for prefix in sorted(buckets):
            idxs = buckets[prefix]
            if len(idxs) > 1:
                idxs = sorted(idxs, key=lambda i: _lazy_digest(winners[i][0], winners[i][1], winners[i][6]))
            need = limit - len(ordered)
            ordered.extend(idxs[:need])
            if len(ordered) >= limit:
                break
        return [winners[idx][:5] for idx in ordered], skipped_family, skipped_capacity


_default_site_exchange_prices = site_exchange_prices
_default_priced_site_candidates = _priced_site_candidates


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
    max_rounds: int | None = None,
    scratch=None,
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
    build_accepts_changed = _accepts_changed_blocks(build)
    commit = getattr(build, "commit", None)
    commit_accepts_changed = commit is not None and _accepts_changed_blocks(commit)
    round_cap = _exchange_round_cap(founders) if max_rounds is None else max(0, int(max_rounds))
    use_incremental = (
        round_cap > 0
        and _priced_site_candidates is _default_priced_site_candidates
        and _price_requests is _default_price_requests
        and site_exchange_prices is _default_site_exchange_prices
        and _IncrementalSitePricer.fits_memory(founders, len(evidence), kept, hazards, reset_rate)
    )
    inc_pricer: _IncrementalSitePricer | None = None
    inc_verified_ok = False
    inc_skipped_recheck = False
    cached_base: np.ndarray | None = None
    for round_idx in range(round_cap):
        haps = coded_alleles(panels, rows, latent)
        capacity_allowed = np.ones(len(kept), dtype=bool)
        for block, panel in enumerate(panels):
            if panel.rows + 2 > row_capacity:
                capacity_allowed[offsets[block] + 1 : offsets[block + 1]] = False
        for obj_site, blk in obj_boundary_blocks.items():
            if bool(eligible_arr[int(offsets[blk])]):
                capacity_allowed[obj_site] = True
        if use_incremental:
            if inc_pricer is None:
                inc_pricer = _IncrementalSitePricer(haps, evidence, kept, hazards, reset_rate=reset_rate)
            offered, skipped_family, skipped_capacity = inc_pricer.candidates(
                haps, effective_eligible, capacity_allowed, is_block_start=block_starts
            )
        else:
            offered, skipped_family, skipped_capacity = _priced_site_candidates(
                haps,
                evidence,
                kept,
                hazards,
                effective_eligible,
                capacity_allowed,
                reset_rate=reset_rate,
                is_block_start=block_starts,
                scratch=scratch,
            )
        record: dict[str, Any] = dict(
            offered=len(offered), scored=0, passing=0,
            skipped_capacity=skipped_capacity, skipped_family=skipped_family,
            pricing_disagreements=[], F=None,
        )
        report["rounds"].append(record)
        trials = []
        for a, b, orig_site, priced_gain, priced_without_top in offered:
            site = orig_site
            block = int(np.searchsorted(offsets, site, side="right") - 1)
            local = int(site - offsets[block])
            if local > 0 and site in obj_boundary_blocks and bool(eligible_arr[int(offsets[block])]):
                site = int(offsets[block])
                local = 0
            trials.append((a, b, site, block, local, priced_gain, priced_without_top, orig_site))

        committed = report["F_committed"]
        if not trials and committed is None:
            break
        fast_round = bool(inc_verified_ok and inc_pricer is not None and cached_base is not None and trials)
        if fast_round:
            engine = None
            is_exact_scorer = True
            base = cached_base
            cached_base = None
        else:
            engine = build(panels, latent)
            is_exact_scorer = _is_exact_site_engine(engine) and _price_requests is _default_price_requests
            base = (
                cached_base
                if (cached_base is not None and is_exact_scorer and not inc_skipped_recheck)
                else np.asarray(engine.per_sample(rows, team), np.float64)
            )
            cached_base = None
            inc_skipped_recheck = False
        current = panel_objective(base)
        record["F"] = current
        if committed is not None:
            report["accepted"][-1]["F_recheck"] = current
            if current < committed - floor:
                raise InvariantError("a site exchange commitment lowered the exact objective")

        # Gate early-exit pruning on both the exact scorer and the unpatched pricer (F-5). Gap hazards use
        # `window._hazard_sum_direct` above `_LOCAL_PROBE` so `float32` switch costs match `_ExchangeScorer` bitwise.
        # Note: pruning stops before scoring dominated tail trials `ti + 1..`, so any disagreement on skipped trials
        # is not appended to `pricing_disagreements`.
        n_trials = len(trials)
        suffix_max_priced: list[float] = []
        if is_exact_scorer and n_trials > 1:
            suffix_max_priced = [0.0] * n_trials
            running = -math.inf
            for ti in range(n_trials - 1, -1, -1):
                pg = float(trials[ti][5])
                if pg > running:
                    running = pg
                suffix_max_priced[ti] = running
        disagreed = False
        passing_trials = []
        obs_f_scale = abs(current)
        batch_swaps_fn = getattr(engine, "per_sample_swaps", None) if engine is not None else None
        batch_scores_cache: np.ndarray | None = None
        batch_start_ti = -1
        for ti, (a, b, site, block, local, priced_gain, priced_without_top, orig_site) in enumerate(trials):
            inc_delta = (
                inc_pricer.last_winner_deltas.get((a, b, orig_site))
                if (fast_round and inc_pricer is not None)
                else None
            )
            if (
                inc_delta is not None
                and abs(float(priced_gain) - floor) > 1e-4
                and abs(float(priced_without_top) - floor) > 1e-4
            ):
                scores = base + inc_delta
                trial = None
                has_entries = bool(local)
                inc_skipped_recheck = True
            else:
                if engine is None:
                    engine = build(panels, latent)
                    batch_swaps_fn = getattr(engine, "per_sample_swaps", None)
                if (
                    batch_scores_cache is None
                    and batch_swaps_fn is not None
                    and (not is_exact_scorer or disagreed)
                    and (n_trials - ti) >= 3
                ):
                    # Evaluate all remaining exact suffix-swap trials in one forward+backward pass on engine._windows.
                    rem_swaps = [(int(tr[0]), int(tr[1]), int(tr[2])) for tr in trials[ti:]]
                    batch_scores_cache = np.asarray(batch_swaps_fn(rows, rem_swaps, team), np.float64)
                    batch_start_ti = ti
                if batch_scores_cache is not None:
                    scores = batch_scores_cache[:, ti - batch_start_ti]
                    trial = None
                    has_entries = bool(local)
                else:
                    trial = _site_trial(rows, panels, latent, a, b, block, local)
                    trial_rows, trial_panels, trial_latent, entries = trial
                    scorer = (
                        (
                            build(trial_panels, trial_latent, changed_blocks=(block,))
                            if build_accepts_changed
                            else build(trial_panels, trial_latent)
                        )
                        if entries
                        else engine
                    )
                    scores = np.asarray(scorer.per_sample(trial_rows, team), np.float64)
                    has_entries = bool(entries)
            delta = scores - base
            gain = float(delta.sum())
            without_top = gain - float(delta.max())
            diff_p = max(abs(priced_gain - gain), abs(priced_without_top - without_top))
            if diff_p > floor:
                record["pricing_disagreements"].append(dict(
                    site=site, rows=[a, b], priced_gain=priced_gain, gain=gain,
                    priced_gain_without_top=priced_without_top, gain_without_top=without_top,
                ))
            if diff_p > max(floor, 1e-9 * max(abs(current), abs(current + gain))):
                disagreed = True
            record["scored"] += 1
            if gain > floor and without_top > floor:
                record["passing"] += 1
                f_after = panel_objective(scores)
                obs_f_scale = max(obs_f_scale, abs(float(f_after)))
                accepted = dict(
                    site=site, block=block, block_site=local, rows=[a, b],
                    samples=int(np.count_nonzero(delta > floor)), gain=gain,
                    priced_gain=priced_gain, priced_gain_without_top=priced_without_top,
                    gain_without_top=without_top, F_before=current, F_after=f_after,
                    round=len(report["rounds"]) - 1,
                )
                passing_trials.append((gain, has_entries, a, b, site, block, local, trial, accepted, scores))
            if is_exact_scorer and not disagreed and passing_trials and ti + 1 < n_trials:
                next_pg = suffix_max_priced[ti + 1]
                top_g = max(item[0] for item in passing_trials)
                f0 = max(obs_f_scale, abs(current + top_g), abs(current + max(0.0, next_pg)))
                f_hi = f0 * (1.0 + 4e-9) + 2.0 * floor
                tq_lo = ties.quantum("refine_F", obs_f_scale)
                tq_hi = ties.quantum("refine_F", f_hi)
                eps_p = max(floor, 1e-9 * f_hi)
                pg_sorted = sorted((float(item[0]) for item in passing_trials), reverse=True)
                chain_lo = pg_sorted[0]
                for g_val in pg_sorted[1:]:
                    if chain_lo - g_val <= tq_hi:
                        chain_lo = g_val
                    else:
                        break
                chain_lo_lo = pg_sorted[0]
                for g_val in pg_sorted[1:]:
                    if chain_lo_lo - g_val <= tq_lo:
                        chain_lo_lo = g_val
                    else:
                        break
                if top_g - chain_lo_lo > ties.WIDE_CLASS_QUANTA * tq_hi:
                    chain_lo = top_g
                if next_pg + eps_p < chain_lo - tq_hi:
                    break
        if round_idx == 0 and inc_pricer is not None and is_exact_scorer and not disagreed and engine is not None:
            win_obj = getattr(engine, "_windows", None)
            if win_obj is not None and not np.any(win_obj.partial):
                inc_verified_ok = True
        if disagreed:
            inc_verified_ok = False
        if not passing_trials:
            break
        gains = [float(item[0]) for item in passing_trials]
        f_scale = max(
            max(abs(float(item[8]["F_before"])), abs(float(item[8]["F_after"])))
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
            _, _, win_a, win_b, win_site, win_block, win_local, win_trial, accepted, win_scores = top_class[0]
        else:
            objective = np.flatnonzero(kept)
            m_sites = len(objective)
            haps_kept = np.ascontiguousarray(np.where(haps[:, objective] >= 0, haps[:, objective], -1), dtype=np.int8)
            base_d0 = [_row_mirror_digest(haps_kept[k]) for k in range(founders)]
            base_d1 = [_row_mirror_digest(_flip_row(haps_kept[k])) for k in range(founders)]

            def _site_tie_key(item):
                _, has_entries_i, a_i, b_i, site_i, _, _, _, _, _ = item
                obj_cut = int(np.searchsorted(objective, site_i))
                ra = np.concatenate((haps_kept[a_i, :obj_cut], haps_kept[b_i, obj_cut:]))
                rb = np.concatenate((haps_kept[b_i, :obj_cut], haps_kept[a_i, obj_cut:]))
                d0 = list(base_d0)
                d1 = list(base_d1)
                d0[a_i] = _row_mirror_digest(ra)
                d0[b_i] = _row_mirror_digest(rb)
                d1[a_i] = _row_mirror_digest(_flip_row(ra))
                d1[b_i] = _row_mirror_digest(_flip_row(rb))
                return (1 if has_entries_i else 0, _panel_swap_mirror_digest(d0, d1), abs(2 * obj_cut - m_sites))

            _, _, win_a, win_b, win_site, win_block, win_local, win_trial, accepted, win_scores = min(
                top_class, key=_site_tie_key
            )
        if win_trial is None:
            win_trial = _site_trial(rows, panels, latent, win_a, win_b, win_block, win_local)
        rows, panels, latent, entries = win_trial
        if entries and commit is not None:
            if commit_accepts_changed:
                commit(panels, latent, changed_blocks=tuple(dict.fromkeys(int(e[0]) for e in entries)))
            else:
                commit(panels, latent)
        if inc_pricer is not None:
            inc_pricer.apply_swap(win_a, win_b, win_site, per_sample_delta=win_scores - base)
        if is_exact_scorer:
            cached_base = np.asarray(win_scores, np.float64).copy()
        entries_out.extend(entries)
        report["accepted"].append(accepted)
        report["F_committed"] = accepted["F_after"]
    else:
        if round_cap > 0:
            report["round_cap_reached"] = True
    if inc_skipped_recheck and report["F_committed"] is not None:
        final_engine = build(panels, latent)
        final_base = np.asarray(final_engine.per_sample(rows, team), np.float64)
        final_f = panel_objective(final_base)
        report["accepted"][-1]["F_recheck"] = final_f
        if final_f < report["F_committed"] - floor:
            raise InvariantError("a site exchange commitment lowered the exact objective")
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
    "posterior_locked_partners",
    "posterior_paint",
    "site_exchange_coarse_grid",
    "site_exchange_pass",
    "site_exchange_prices",
    "spliced_identity",
    "with_exchange_row",
    "with_splice_row",
]
