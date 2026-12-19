"""One pilot block of the observation pilot: discovery's own strict fit, decoded under discovery's binned switching
model.

A pilot block is fitted by the real discovery block search (science.discovery.run.discover_block) at the strict rate.
Its founders (latent alleles, unknown allele -1) plus one unknown copy (allele unknown, its own latent row) define the
states of a sample: unordered pairs of rows ordered contiguously by unknown-copy count (0, 1, 2). Under discovery's
model a state costs, per observed site,

    -log[(1 - eps0) P + eps0 B] + lambda (number of unknown copies),

P the state's predictive likelihood (science.shared.emissions: an unknown allele is Bernoulli(1/2), two copies of one
row share it), B the cohort likelihood and lambda discovery's unknown-copy cost. Between adjacent bins, switching one
homologue costs the per-edge copying switch cost ``c1`` (without discovery's path divisor) and switching both
homologues simultaneously costs ``2 * c1`` (exact O(B K^2) H4 multiset edit-distance Viterbi, exact for any sign of
``unknown_entry``). decode_units takes each sample's Viterbi path and returns, per sample, the log likelihood
log[(1 - e) P + e B] summed over its cells of known states (no unknown copy) at every rate e of a grid, and the count
of those cells: one (sample, block) unit of the outlier-rate estimate (science.observation.estimate).

Samples are decoded in parallel; a sample's path and sums do not depend on the others or on the thread count.
"""

from __future__ import annotations

import hashlib
import heapq
import math

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel
from ..discovery.api import edge_penalties, hmm_bin_layout
from ..shared.emissions import pair_code, predictive_likelihood
from ..shared.observation import misread_unordered
from ..shared.parameters import PATH_DIVISOR, UNKNOWN_ALLELE_PRIOR
from ..shared.symmetry import symmetric_site_cap_split

if UNKNOWN_ALLELE_PRIOR != 0.5:
    raise ValueError("pilot._decode factored form requires UNKNOWN_ALLELE_PRIOR == 0.5")

_LL_FLOOR = 1e-300

__all__ = ["pilot_block_indices", "decode_units"]


def pilot_block_indices(contig: str, n_blocks: int, count: int) -> np.ndarray:
    """int64[count] ascending: the ``count`` blocks of ``contig`` (of ``n_blocks``) with the smallest keyed hashes,
    a choice that depends only on the contig's name and the block indices."""
    n_blocks = max(0, int(n_blocks))
    count = max(0, min(int(count), n_blocks))
    def rank(index):
        return hashlib.sha256(f"observation-pilot/{contig}/{index}".encode()).digest(), index

    chosen = heapq.nsmallest(count, range(n_blocks), key=rank)
    return np.asarray(sorted(chosen), dtype=np.int64)


@kernel(
    overloads=(
        "f64[3]:ro, f64[2]:ro, b[2]:ro, i8[2]:ro, i64[1]:ro, i64, f64, "
        "f64[3]:ro, f64, f64[1]:ro, f64, f64[1]:ro, f64[2], i64[1]"
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _decode(
    likelihoods, background_likelihoods, observed, alleles, bin_edges, unknown_row,
    decode_rate, cohort, unknown_entry, switch_penalties, allele_misread, grid,
    unit_ll, unit_cells,
):
    n_samples, n_sites, _ = likelihoods.shape
    k_founders = unknown_row
    n_pairs = k_founders * (k_founders + 1) // 2
    n_states = n_pairs + k_founders + 1
    st_uu = n_pairs + k_founders
    n_bins = bin_edges.shape[0] - 1
    if n_bins <= 0 or n_sites <= 0:
        return
    # Contiguous state layout matching science/discovery/fixed_k/assign.py:
    #   0 .. n_pairs - 1                 : known pairs (i, j), 0 <= i <= j < K  (u = 0)
    #   n_pairs .. n_pairs + K - 1       : (r, K), 0 <= r < K                   (u = 1)
    #   n_pairs + K                      : (K, K)                               (u = 2)
    first_row = np.empty(n_states, dtype=np.int64)
    second_row = np.empty(n_states, dtype=np.int64)
    state = 0
    for a in range(k_founders):
        for b in range(a, k_founders):
            first_row[state] = a
            second_row[state] = b
            state += 1
    for r in range(k_founders):
        first_row[n_pairs + r] = r
        second_row[n_pairs + r] = k_founders
    first_row[st_uu] = k_founders
    second_row[st_uu] = k_founders
    # Hoist pair_code and single-known allele codes once across all samples (A11-14).
    pair_codes = np.empty((n_pairs, n_sites), dtype=np.uint8)
    for st in range(n_pairs):
        a = first_row[st]
        b = second_row[st]
        same = a == b
        for site in range(n_sites):
            pair_codes[st, site] = np.uint8(pair_code(alleles[a, site], alleles[b, site], same))
    u1_codes = np.empty((k_founders, n_sites), dtype=np.uint8)
    for r in range(k_founders):
        for site in range(n_sites):
            h = alleles[r, site]
            u1_codes[r, site] = np.uint8(0 if h == 0 else (1 if h == 1 else 2))

    one_m_rate = 1.0 - decode_rate
    add_pen = unknown_entry if unknown_entry >= 0.0 else 0.0
    drop_pen = -unknown_entry if unknown_entry < 0.0 else 0.0

    for n in prange(n_samples):
        transformed = (
            np.empty((n_sites, 3), dtype=np.float64)
            if allele_misread != 0.0
            else np.empty((0, 3), dtype=np.float64)
        )
        valid = np.zeros(n_sites, dtype=np.bool_)
        em_known = np.zeros((n_sites, 7), dtype=np.float64)
        em_u1 = np.zeros((n_sites, 3), dtype=np.float64)
        em_u2 = np.zeros(n_sites, dtype=np.float64)
        for site in range(n_sites):
            if not observed[n, site]:
                continue
            l0 = likelihoods[n, site, 0]
            l1 = likelihoods[n, site, 1]
            l2 = likelihoods[n, site, 2]
            gl_sum = l0 + l1 + l2
            if not (l0 >= 0.0 and l1 >= 0.0 and l2 >= 0.0 and math.isfinite(gl_sum) and gl_sum > 0.0):
                continue
            valid[site] = True
            if allele_misread != 0.0:
                l0, l1, l2 = misread_unordered(l0, l1, l2, allele_misread)
                transformed[site, 0] = l0
                transformed[site, 1] = l1
                transformed[site, 2] = l2
            bg_term = decode_rate * background_likelihoods[n, site]
            for code in range(7):
                p = predictive_likelihood(l0, l1, l2, code)
                val = one_m_rate * p + bg_term
                if val < _LL_FLOOR:
                    val = _LL_FLOOR
                em_known[site, code] = math.log(val)
            q0 = cohort[n, site, 0]
            q2 = cohort[n, site, 1]
            q1 = 1.0 - (q0 + q2)
            if q1 < 0.0:
                q1 = 0.0
            half_q1 = 0.5 * q1
            f_alt = q2 + half_q1
            f_ref = q0 + half_q1
            w0 = f_ref * l0 + f_alt * l1
            w1 = f_ref * l1 + f_alt * l2
            v0 = one_m_rate * w0 + bg_term
            if v0 < _LL_FLOOR:
                v0 = _LL_FLOOR
            v1 = one_m_rate * w1 + bg_term
            if v1 < _LL_FLOOR:
                v1 = _LL_FLOOR
            v2 = one_m_rate * (UNKNOWN_ALLELE_PRIOR * (w0 + w1)) + bg_term
            if v2 < _LL_FLOOR:
                v2 = _LL_FLOOR
            em_u1[site, 0] = math.log(v0)
            em_u1[site, 1] = math.log(v1)
            em_u1[site, 2] = math.log(v2)
            p_uu = (q0 * l0 + q2 * l2) + q1 * l1
            v_uu = one_m_rate * p_uu + bg_term
            if v_uu < _LL_FLOOR:
                v_uu = _LL_FLOOR
            em_u2[site] = math.log(v_uu)

        retained = transformed if allele_misread != 0.0 else likelihoods[n]
        emission = np.zeros((n_states, n_bins), dtype=np.float64)
        for st in range(n_pairs):
            for b_idx in range(n_bins):
                total = 0.0
                for site in range(bin_edges[b_idx], bin_edges[b_idx + 1]):
                    total += em_known[site, pair_codes[st, site]]
                emission[st, b_idx] = total
        for r in range(k_founders):
            st = n_pairs + r
            for b_idx in range(n_bins):
                total = 0.0
                for site in range(bin_edges[b_idx], bin_edges[b_idx + 1]):
                    total += em_u1[site, u1_codes[r, site]]
                emission[st, b_idx] = total
        for b_idx in range(n_bins):
            total = 0.0
            for site in range(bin_edges[b_idx], bin_edges[b_idx + 1]):
                total += em_u2[site]
            emission[st_uu, b_idx] = total

        # Exact O(B K^2) H4 1+2-homologue Viterbi recurrence with symmetric entry/drop penalties (A37-07,
        # matching science/shared/calibration.py and science/discovery/fixed_k/assign.py):
        # - unknown_entry >= 0: add_pen = unknown_entry, drop_pen = 0 (gaining unknown pays add_pen; bin 0: u*add_pen)
        # - unknown_entry < 0 : add_pen = 0, drop_pen = -unknown_entry (gaining known pays drop_pen; bin 0: (2-u)*drop)
        # Every transition cost is >= d * c1 >= 0 with exact detailed balance and chromosome-reversal invariance.
        # Tie-breaking: staying wins ties (score[st] >= enter); among switches, earliest source index wins.
        score = np.empty(n_states, dtype=np.float64)
        new_score = np.empty(n_states, dtype=np.float64)
        for st in range(n_pairs):
            score[st] = emission[st, 0] - 2.0 * drop_pen
        for r in range(k_founders):
            score[n_pairs + r] = emission[n_pairs + r, 0] - add_pen - drop_pen
        score[st_uu] = emission[st_uu, 0] - 2.0 * add_pen
        back = np.zeros((n_bins, n_states), dtype=np.int64)
        best_wk = np.empty(k_founders, dtype=np.float64)
        best_wk_src = np.empty(k_founders, dtype=np.int64)
        for b_idx in range(1, n_bins):
            c1 = switch_penalties[b_idx - 1]
            c2 = 2.0 * c1
            c1_ku = c1 + add_pen
            c2_ku = c2 + add_pen
            c2_2u = c2 + 2.0 * add_pen
            c1_uk = c1 + drop_pen
            c2_uk = c2 + drop_pen
            c2_2k = c2 + 2.0 * drop_pen
            for r in range(k_founders):
                best_wk[r] = -np.inf
                best_wk_src[r] = -1
            best0 = -np.inf
            best0_src = -1
            for st in range(n_pairs):
                v = score[st]
                if best0_src < 0 or v > best0:
                    best0 = v
                    best0_src = st
                i = first_row[st]
                j = second_row[st]
                if best_wk_src[i] < 0 or v > best_wk[i]:
                    best_wk[i] = v
                    best_wk_src[i] = st
                if j != i and (best_wk_src[j] < 0 or v > best_wk[j]):
                    best_wk[j] = v
                    best_wk_src[j] = st
            best1 = -np.inf
            best1_src = -1
            for r in range(k_founders):
                v = score[n_pairs + r]
                if best1_src < 0 or v > best1:
                    best1 = v
                    best1_src = n_pairs + r
            best2 = score[st_uu]
            # Update known pairs {i, j} (u = 0)
            if n_pairs > 0:
                d2_to_pair = best0 - c2
                d2_to_pair_src = best0_src
                v_tmp = best1 - c2_uk
                if v_tmp > d2_to_pair:
                    d2_to_pair = v_tmp
                    d2_to_pair_src = best1_src
                v_tmp = best2 - c2_2k
                if v_tmp > d2_to_pair:
                    d2_to_pair = v_tmp
                    d2_to_pair_src = st_uu
                for st in range(n_pairs):
                    i = first_row[st]
                    j = second_row[st]
                    enter = best_wk[i] - c1
                    enter_src = best_wk_src[i]
                    if j != i:
                        v = best_wk[j] - c1
                        src = best_wk_src[j]
                        if v > enter or (v == enter and src < enter_src):
                            enter = v
                            enter_src = src
                    v = score[n_pairs + i] - c1_uk
                    src = n_pairs + i
                    if v > enter or (v == enter and src < enter_src):
                        enter = v
                        enter_src = src
                    if j != i:
                        v = score[n_pairs + j] - c1_uk
                        src = n_pairs + j
                        if v > enter or (v == enter and src < enter_src):
                            enter = v
                            enter_src = src
                    if d2_to_pair > enter or (d2_to_pair == enter and d2_to_pair_src < enter_src):
                        enter = d2_to_pair
                        enter_src = d2_to_pair_src
                    if score[st] >= enter:
                        back[b_idx, st] = st
                        new_score[st] = score[st] + emission[st, b_idx]
                    else:
                        back[b_idx, st] = enter_src
                        new_score[st] = enter + emission[st, b_idx]
            # Update (r, U) (u = 1)
            if k_founders > 0:
                tail_u1 = best0 - c2_ku
                tail_u1_src = best0_src
                v_tmp = best1 - c1
                if v_tmp > tail_u1:
                    tail_u1 = v_tmp
                    tail_u1_src = best1_src
                v_tmp = best2 - c1_uk
                if v_tmp > tail_u1:
                    tail_u1 = v_tmp
                    tail_u1_src = st_uu
                for r in range(k_founders):
                    st = n_pairs + r
                    enter = best_wk[r] - c1_ku
                    enter_src = best_wk_src[r]
                    if tail_u1 > enter or (tail_u1 == enter and tail_u1_src < enter_src):
                        enter = tail_u1
                        enter_src = tail_u1_src
                    if score[st] >= enter:
                        back[b_idx, st] = st
                        new_score[st] = score[st] + emission[st, b_idx]
                    else:
                        back[b_idx, st] = enter_src
                        new_score[st] = enter + emission[st, b_idx]
            # Update (U, U) (u = 2)
            enter = -np.inf
            enter_src = -1
            if best0_src >= 0:
                enter = best0 - c2_2u
                enter_src = best0_src
            if best1_src >= 0:
                v1 = best1 - c1_ku
                if enter_src < 0 or v1 > enter:
                    enter = v1
                    enter_src = best1_src
            if enter_src < 0 or score[st_uu] >= enter:
                back[b_idx, st_uu] = st_uu
                new_score[st_uu] = score[st_uu] + emission[st_uu, b_idx]
            else:
                back[b_idx, st_uu] = enter_src
                new_score[st_uu] = enter + emission[st_uu, b_idx]
            for st in range(n_states):
                score[st] = new_score[st]
        path = np.empty(n_bins, dtype=np.int64)
        last = 0
        for st in range(1, n_states):
            if score[st] > score[last]:
                last = st
        path[n_bins - 1] = last
        for b_idx in range(n_bins - 1, 0, -1):
            path[b_idx - 1] = back[b_idx, path[b_idx]]
        cells = 0
        for b_idx in range(n_bins):
            st = path[b_idx]
            if st >= n_pairs:
                continue
            for site in range(bin_edges[b_idx], bin_edges[b_idx + 1]):
                if not valid[site]:
                    continue
                l0 = retained[site, 0]
                l1 = retained[site, 1]
                l2 = retained[site, 2]
                p = predictive_likelihood(l0, l1, l2, int(pair_codes[st, site]))
                background = background_likelihoods[n, site]
                cells += 1
                for g in range(grid.shape[0]):
                    val = (1.0 - grid[g]) * p + grid[g] * background
                    if val < _LL_FLOOR:
                        val = _LL_FLOOR
                    unit_ll[n, g] += math.log(val)
        unit_cells[n] = cells


def decode_units(
    likelihoods: np.ndarray,
    background: np.ndarray,
    observed: np.ndarray,
    latent: np.ndarray,
    *,
    snps_per_bin: int | None = None,
    cohort: np.ndarray,
    switch_penalty: float | None = None,
    intervals: np.ndarray | None = None,
    max_bin_morgans: float = 0.00025,
    unknown_entry: float = 0.0,
    decode_rate: float,
    allele_misread: float = 0.0,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(unit log likelihoods float64[N, G], unit cells int64[N]) of one pilot block (module docstring).
    ``likelihoods`` float64[N, L, 3] normalised genotype likelihoods at the block's kept sites, ``background`` float64[N, L]
    their leave-one-out redraw likelihoods, ``cohort`` float64[N, L, 2] the cells' leave-one-out cohort homozygote
    shares (q0, q2: the unexplained copy's law, science.shared.misfit), ``observed`` bool[N, L] the cells the paths read and score, ``latent``
    int8[K, L] the fitted founders' alleles (-1 unknown).

    When ``intervals`` (float64[max(0, L - 1)] Morgans between adjacent kept sites) is supplied, bins follow
    discovery's Option 4B Morgan HMM layout (``hmm_bin_layout`` at ``max_bin_morgans``) and adjacent bins pay exact
    per-edge copying-process switch costs without discovery's path divisor (``edge_penalties / PATH_DIVISOR``).
    When ``intervals`` is omitted (unit fixtures without a map), falls back to fixed-width ``bin_layout`` bins and
    scalar ``switch_penalty``.
    """
    n = likelihoods.shape[0]
    n_sites = likelihoods.shape[1]
    unit_ll = np.zeros((n, len(grid)), dtype=np.float64)
    unit_cells = np.zeros(n, dtype=np.int64)
    if n_sites == 0:
        return unit_ll, unit_cells
    if intervals is not None:
        iv = np.ascontiguousarray(intervals, dtype=np.float64)
        expected_len = max(0, n_sites - 1)
        if iv.ndim != 1 or len(iv) != expected_len:
            raise ValueError(f"intervals must have shape ({expected_len},); got {iv.shape}")
        morgans = np.zeros(n_sites, dtype=np.float64)
        if n_sites > 1:
            morgans[1:] = np.cumsum(np.maximum(iv, 0.0))
        bin_starts, bin_stops = hmm_bin_layout(morgans, float(max_bin_morgans))
        edges = np.empty(len(bin_starts) + 1, dtype=np.int64)
        edges[0] = 0
        edges[1:] = bin_stops
        penalties = np.ascontiguousarray(
            edge_penalties(morgans, bin_starts, bin_stops, int(latent.shape[0])) / PATH_DIVISOR,
            dtype=np.float64,
        )
    else:
        if snps_per_bin is None or switch_penalty is None:
            raise ValueError("snps_per_bin and switch_penalty are required when intervals is omitted")
        bins = symmetric_site_cap_split(0, n_sites, int(snps_per_bin))
        n_bins = len(bins)
        edges = np.empty(n_bins + 1, dtype=np.int64)
        edges[0] = 0
        for idx, (_lo, hi) in enumerate(bins):
            edges[idx + 1] = hi
        penalties = np.full(max(0, n_bins - 1), float(switch_penalty), dtype=np.float64)
    rows = np.full((latent.shape[0] + 1, n_sites), -1, dtype=np.int8)
    rows[:-1] = latent

    def frozen(array, dtype):
        out = np.ascontiguousarray(array, dtype=dtype)
        if out.flags.writeable:
            out = out.view()
            out.flags.writeable = False
        return out

    with bounded_team(max(1, int(likelihoods.shape[0]))):
        _decode(
            frozen(likelihoods, np.float64), frozen(background, np.float64), frozen(observed, np.bool_),
            frozen(rows, np.int8), frozen(edges, np.int64), int(latent.shape[0]),
            float(decode_rate), frozen(cohort, np.float64), float(unknown_entry),
            frozen(penalties, np.float64),
            float(allele_misread),
            frozen(grid, np.float64), unit_ll, unit_cells,
        )
    return unit_ll, unit_cells
