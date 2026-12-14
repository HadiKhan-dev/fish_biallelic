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

from ..shared.observation import misread_unordered

import hashlib
import math

import numpy as np
from numba import prange, types

from ...core.kernels import kernel
from ..discovery.api import edge_penalties, hmm_bin_layout
from ..shared.emissions import pair_code, predictive_likelihood
from ..shared.parameters import PATH_DIVISOR, UNKNOWN_ALLELE_PRIOR
from ..shared.symmetry import symmetric_site_cap_split

if UNKNOWN_ALLELE_PRIOR != 0.5:
    raise ValueError("pilot._decode factored form requires UNKNOWN_ALLELE_PRIOR == 0.5")

__all__ = ["pilot_block_indices", "decode_units"]


def pilot_block_indices(contig: str, n_blocks: int, count: int) -> np.ndarray:
    """int64[count] ascending: the ``count`` blocks of ``contig`` (of ``n_blocks``) with the smallest keyed hashes,
    a choice that depends only on the contig's name and the block indices."""
    count = min(int(count), int(n_blocks))
    keys = [hashlib.sha256(f"observation-pilot/{contig}/{index}".encode()).digest() for index in range(n_blocks)]
    chosen = sorted(range(n_blocks), key=lambda index: keys[index])[:count]
    return np.asarray(sorted(chosen), dtype=np.int64)


_B1 = types.Array(types.boolean, 2, "C", readonly=True)
_F3 = types.Array(types.float64, 3, "C", readonly=True)
_F2 = types.Array(types.float64, 2, "C", readonly=True)
_F1 = types.Array(types.float64, 1, "C", readonly=True)


@kernel(
    overloads=(
        (
            _F3, _F2, _B1, types.Array(types.int8, 2, "C", readonly=True),
            types.Array(types.int64, 1, "C", readonly=True), types.int64,
            types.float64, _F3, types.float64, _F1, types.float64, _F1,
            types.Array(types.float64, 2, "C"), types.Array(types.int64, 1, "C"),
        ),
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
    for n in prange(n_samples):
        transformed = np.empty((n_sites, 3)) if allele_misread != 0.0 else np.empty((0, 3))
        for site in range(n_sites):
            if observed[n, site]:
                l0, l1, l2 = likelihoods[n, site]
                if allele_misread != 0.0:
                    transformed[site, 0], transformed[site, 1], transformed[site, 2] = misread_unordered(l0, l1, l2, allele_misread)
        retained = transformed if allele_misread != 0.0 else likelihoods[n]
        emission = np.zeros((n_states, n_bins))
        for st in range(n_states):
            a = first_row[st]
            b = second_row[st]
            same = (a == b) and (a < k_founders)
            u_cnt = (1 if a == k_founders else 0) + (1 if b == k_founders else 0)
            for b_idx in range(n_bins):
                total = 0.0
                for site in range(bin_edges[b_idx], bin_edges[b_idx + 1]):
                    if not observed[n, site]:
                        continue
                    l0 = retained[site, 0]
                    l1 = retained[site, 1]
                    l2 = retained[site, 2]
                    background = background_likelihoods[n, site]
                    q0 = cohort[n, site, 0]
                    q2 = cohort[n, site, 1]
                    q1 = 1.0 - (q0 + q2)
                    if q1 < 0.0:
                        q1 = 0.0
                    if u_cnt == 2:
                        # two unexplained copies: the genotype drawn from the cohort genotype law
                        p = (q0 * l0 + q2 * l2) + q1 * l1
                    elif u_cnt == 1:
                        # one unexplained copy beside a fitted row: its allele drawn from the cohort (ALT with
                        # f = q2 + q1 / 2); an uncalled allele of the row keeps the shared UNKNOWN_ALLELE_PRIOR = 0.5
                        # (Bernoulli(1/2)) of an unknown founder allele
                        h = alleles[a, site]
                        half_q1 = 0.5 * q1
                        f_alt = q2 + half_q1
                        f_ref = q0 + half_q1
                        with_ref = f_ref * l0 + f_alt * l1
                        with_alt = f_ref * l1 + f_alt * l2
                        p = (
                            with_ref
                            if h == 0
                            else (with_alt if h == 1 else UNKNOWN_ALLELE_PRIOR * (with_ref + with_alt))
                        )
                    else:
                        p = predictive_likelihood(l0, l1, l2, pair_code(alleles[a, site], alleles[b, site], same))
                    total += math.log((1.0 - decode_rate) * p + decode_rate * background)
                emission[st, b_idx] = total
        # Exact O(B K^2) H4 1+2-homologue Viterbi recurrence (exact for any sign of unknown_entry).
        # Transition cost from s' to s across edge b_idx - 1 (c1 = switch_penalties[b_idx - 1], c2 = 2 * c1):
        #   d_edit(s', s) * c1 + unknown_entry * max(0, u(s) - u(s')),
        # clamped non-negative when u(s) > u(s') (B-280: prevents known <-> unknown oscillation arbitrage
        # when unknown_entry < 0 and c1 is small, matching fixed_k/assign.py and shared/calibration.py).
        # Tie-breaking: staying wins ties (score[st] >= enter); among switches, earliest source index wins.
        score = np.empty(n_states, dtype=np.float64)
        new_score = np.empty(n_states, dtype=np.float64)
        for st in range(n_pairs):
            score[st] = emission[st, 0]
        for r in range(k_founders):
            score[n_pairs + r] = emission[n_pairs + r, 0] - unknown_entry
        score[st_uu] = emission[st_uu, 0] - 2.0 * unknown_entry
        back = np.zeros((n_bins, n_states), dtype=np.int64)
        best_wk = np.empty(k_founders, dtype=np.float64)
        best_wk_src = np.empty(k_founders, dtype=np.int64)
        for b_idx in range(1, n_bins):
            c1 = switch_penalties[b_idx - 1]
            c2 = 2.0 * c1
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
            best2_src = st_uu
            all_best = best0
            all_src = best0_src
            if best1_src >= 0 and (all_src < 0 or best1 > all_best):
                all_best = best1
                all_src = best1_src
            if all_src < 0 or best2 > all_best:
                all_best = best2
                all_src = best2_src
            # Update known pairs {i, j} (u = 0)
            for st in range(n_pairs):
                i = first_row[st]
                j = second_row[st]
                s1 = best_wk[i]
                s1_src = best_wk_src[i]
                if j != i:
                    v = best_wk[j]
                    src = best_wk_src[j]
                    if v > s1 or (v == s1 and src < s1_src):
                        s1 = v
                        s1_src = src
                v = score[n_pairs + i]
                src = n_pairs + i
                if v > s1 or (v == s1 and src < s1_src):
                    s1 = v
                    s1_src = src
                if j != i:
                    v = score[n_pairs + j]
                    src = n_pairs + j
                    if v > s1 or (v == s1 and src < s1_src):
                        s1 = v
                        s1_src = src
                enter = s1 - c1
                enter_src = s1_src
                v2 = all_best - c2
                if v2 > enter or (v2 == enter and all_src < enter_src):
                    enter = v2
                    enter_src = all_src
                if score[st] >= enter:
                    back[b_idx, st] = st
                    new_score[st] = score[st] + emission[st, b_idx]
                else:
                    back[b_idx, st] = enter_src
                    new_score[st] = enter + emission[st, b_idx]
            # Update (r, U) (u = 1)
            c1_ku = c1 + unknown_entry
            if c1_ku < 0.0:
                c1_ku = 0.0
            c2_ku = c2 + unknown_entry
            if c2_ku < 0.0:
                c2_ku = 0.0
            c2_2u = c2 + 2.0 * unknown_entry
            if c2_2u < 0.0:
                c2_2u = 0.0
            b12 = best1
            b12_src = best1_src
            if b12_src < 0 or best2 > b12:
                b12 = best2
                b12_src = best2_src
            v_d2_u1 = best0 - c2_ku
            for r in range(k_founders):
                st = n_pairs + r
                enter = best_wk[r] - c1_ku
                enter_src = best_wk_src[r]
                v_b12 = b12 - c1
                if v_b12 > enter or (v_b12 == enter and b12_src < enter_src):
                    enter = v_b12
                    enter_src = b12_src
                if v_d2_u1 > enter or (v_d2_u1 == enter and best0_src < enter_src):
                    enter = v_d2_u1
                    enter_src = best0_src
                if score[st] >= enter:
                    back[b_idx, st] = st
                    new_score[st] = score[st] + emission[st, b_idx]
                else:
                    back[b_idx, st] = enter_src
                    new_score[st] = enter + emission[st, b_idx]
            # Update (U, U) (u = 2)
            enter = best1 - c1_ku
            enter_src = best1_src
            v2 = best0 - c2_2u
            if best0_src >= 0 and (enter_src < 0 or v2 > enter or (v2 == enter and best0_src < enter_src)):
                enter = v2
                enter_src = best0_src
            if score[st_uu] >= enter:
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
            a = first_row[st]
            b = second_row[st]
            same = a == b
            for site in range(bin_edges[b_idx], bin_edges[b_idx + 1]):
                if not observed[n, site]:
                    continue
                l0 = retained[site, 0]
                l1 = retained[site, 1]
                l2 = retained[site, 2]
                p = predictive_likelihood(l0, l1, l2, pair_code(alleles[a, site], alleles[b, site], same))
                background = background_likelihoods[n, site]
                cells += 1
                for g in range(grid.shape[0]):
                    unit_ll[n, g] += math.log((1.0 - grid[g]) * p + grid[g] * background)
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
        out = out.copy() if out.flags.writeable else out
        out.flags.writeable = False
        return out

    _decode(
        frozen(likelihoods, np.float64), frozen(background, np.float64), frozen(observed, np.bool_),
        frozen(rows, np.int8), frozen(edges, np.int64), int(latent.shape[0]),
        float(decode_rate), frozen(cohort, np.float64), float(unknown_entry),
        frozen(penalties, np.float64),
        float(allele_misread),
        frozen(grid, np.float64), unit_ll, unit_cells,
    )
    return unit_ll, unit_cells
