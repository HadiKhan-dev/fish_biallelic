"""One pilot block of the observation pilot: discovery's own strict fit, decoded under discovery's binned switching
model.

A pilot block is fitted by the real discovery block search (science.discovery.run.discover_block) at the strict rate.
Its founders (latent alleles, unknown allele -1) plus one unknown copy (allele unknown, its own latent row) define the
states of a sample: unordered pairs of rows ordered contiguously by unknown-copy count (0, 1, 2). Under discovery's
model a state costs, per observed site,

    -log[(1 - eps0) P + eps0 B],

where P is the state's predictive likelihood and B is the cohort likelihood. An unknown allele is
Bernoulli(1/2) and two copies of one row share it. The path charges max(unknown_entry, 0) for each
unknown copy initially and each increase in unknown count. For negative unknown_entry, its magnitude
is instead charged for each known copy initially and each decrease in unknown count. Between adjacent bins, switching one
homologue costs the per-edge copying switch cost ``c1`` (without discovery's path divisor) and switching both
homologues simultaneously costs ``2 * c1`` (exact O(B K^2) H4 multiset edit-distance Viterbi, exact for any sign of
``unknown_entry``). decode_units uses forward and backward maxima
to weight the known-state log likelihoods in each bin. It returns a grid of weighted sums
and the rounded known-state mass for each sample block.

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
from ..shared.viterbi12 import viterbi_12_fb_inplace

if UNKNOWN_ALLELE_PRIOR != 0.5:
    raise ValueError("pilot._decode factored form requires UNKNOWN_ALLELE_PRIOR == 0.5")

_LL_FLOOR = 1e-300
# Tempered Boltzmann inverse temperature for per-bin max-sum marginal state averaging (D03-47):
# provides a C^infty smooth ~+-1 nat transition band across state switches and known/unknown boundaries
# while suppressing O(K^2) multiplicity leakage from far-suboptimal pairs at K = 30.
_PILOT_SOFTMAX_BETA = 4.0

__all__ = ["pilot_block_indices", "decode_units"]


def pilot_block_indices(
    contig: str,
    n_blocks: int,
    count: int,
    *,
    midpoints_bp: np.ndarray | None = None,
) -> np.ndarray:
    """int64[count] ascending: the ``count`` blocks of ``contig`` (of ``n_blocks``) with the smallest keyed hashes.

    When ``midpoints_bp`` (int64[n_blocks], physical block midpoints in bp) is supplied, blocks are hashed by
    ``observation-pilot/{contig}/bp/{midpoint_bp}`` so a local upstream boundary shift does not re-hash downstream
    blocks on the contig (D03-26). Otherwise falls back to ordinal index hashing.
    """
    n_blocks = max(0, int(n_blocks))
    count = max(0, min(int(count), n_blocks))
    if midpoints_bp is not None:
        mids = np.asarray(midpoints_bp, dtype=np.int64)
        if mids.shape != (n_blocks,):
            raise ValueError(f"midpoints_bp must have shape ({n_blocks},); got {mids.shape}")

        def rank(index):
            bp = int(mids[index])
            return hashlib.sha256(f"observation-pilot/{contig}/bp/{bp}".encode()).digest(), bp, index
    else:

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
    # Contiguous state layout matching science/shared/viterbi12.py:
    #   0 .. n_pairs - 1                 : known pairs (i, j), 0 <= i <= j < K  (u = 0)
    #   n_pairs .. n_pairs + K - 1       : (r, K), 0 <= r < K                   (u = 1)
    #   n_pairs + K                      : (K, K)                               (u = 2)
    first_idx = np.empty(n_pairs, dtype=np.int64)
    second_idx = np.empty(n_pairs, dtype=np.int64)
    state = 0
    for a in range(k_founders):
        for b in range(a, k_founders):
            first_idx[state] = a
            second_idx[state] = b
            state += 1
    # Hoist pair_code and single-known allele codes once across all samples (A11-14).
    pair_codes = np.empty((n_pairs, n_sites), dtype=np.uint8)
    for st in range(n_pairs):
        a = first_idx[st]
        b = second_idx[st]
        same = a == b
        for site in range(n_sites):
            pair_codes[st, site] = np.uint8(pair_code(alleles[a, site], alleles[b, site], same))
    u1_codes = np.empty((k_founders, n_sites), dtype=np.uint8)
    for r in range(k_founders):
        for site in range(n_sites):
            h = alleles[r, site]
            u1_codes[r, site] = np.uint8(0 if h == 0 else (1 if h == 1 else 2))

    one_m_rate = 1.0 - decode_rate
    k_alloc = max(1, k_founders)
    pair_alloc = max(1, n_pairs)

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
        em_bins = np.zeros((n_bins, n_states), dtype=np.float64)
        for b_idx in range(n_bins):
            s_lo = bin_edges[b_idx]
            s_hi = bin_edges[b_idx + 1]
            for st in range(n_pairs):
                total = 0.0
                for site in range(s_lo, s_hi):
                    total += em_known[site, pair_codes[st, site]]
                em_bins[b_idx, st] = total
            for r in range(k_founders):
                total = 0.0
                for site in range(s_lo, s_hi):
                    total += em_u1[site, u1_codes[r, site]]
                em_bins[b_idx, n_pairs + r] = total
            total = 0.0
            for site in range(s_lo, s_hi):
                total += em_u2[site]
            em_bins[b_idx, st_uu] = total

        # Exact O(B K^2) H4 forward-backward max-marginal Viterbi + Boltzmann marginal state averaging (D03-47).
        # Smooth across every state switch and known/unknown boundary, strictly chromosome-mirror, REF/ALT-swap,
        # and founder-permutation invariant.
        alpha = np.empty((n_bins, n_states), dtype=np.float64)
        beta = np.empty((n_bins, n_states), dtype=np.float64)
        best_wk = np.empty(k_alloc, dtype=np.float64)
        best_ku = np.empty(k_alloc, dtype=np.float64)
        g_buf = np.empty(n_states, dtype=np.float64)
        g_wk = np.empty(k_alloc, dtype=np.float64)
        g_ku = np.empty(k_alloc, dtype=np.float64)
        viterbi_12_fb_inplace(
            em_bins,
            first_idx,
            second_idx,
            switch_penalties,
            unknown_entry,
            k_founders,
            alpha,
            beta,
            best_wk,
            best_ku,
            g_buf,
            g_wk,
            g_ku,
        )

        active_st = np.empty(pair_alloc, dtype=np.int64)
        active_w = np.empty(pair_alloc, dtype=np.float64)
        code_w = np.empty(7, dtype=np.float64)
        cells_f = 0.0
        for b_idx in range(n_bins):
            a_bi = alpha[b_idx]
            b_bi = beta[b_idx]
            bin_max = a_bi[0] + b_bi[0]
            for st in range(1, n_states):
                sc = a_bi[st] + b_bi[st]
                if sc > bin_max:
                    bin_max = sc
            w_sum = 0.0
            n_act = 0
            for st in range(n_states):
                scaled = _PILOT_SOFTMAX_BETA * ((a_bi[st] + b_bi[st]) - bin_max)
                if scaled > -40.0:
                    w = math.exp(scaled)
                    w_sum += w
                    if st < n_pairs:
                        active_st[n_act] = st
                        active_w[n_act] = w
                        n_act += 1
            if n_act == 0 or w_sum <= 0.0:
                continue
            inv_w = 1.0 / w_sum
            w_known = 0.0
            for ai in range(n_act):
                w = active_w[ai] * inv_w
                active_w[ai] = w
                w_known += w
            for site in range(bin_edges[b_idx], bin_edges[b_idx + 1]):
                if not valid[site]:
                    continue
                cells_f += w_known
                for c in range(7):
                    code_w[c] = 0.0
                for ai in range(n_act):
                    code_w[pair_codes[active_st[ai], site]] += active_w[ai]
                l0 = retained[site, 0]
                l1 = retained[site, 1]
                l2 = retained[site, 2]
                background = background_likelihoods[n, site]
                for c in range(7):
                    cw = code_w[c]
                    if cw <= 0.0:
                        continue
                    p = predictive_likelihood(l0, l1, l2, c)
                    for g in range(grid.shape[0]):
                        val = (1.0 - grid[g]) * p + grid[g] * background
                        if val < _LL_FLOOR:
                            val = _LL_FLOOR
                        unit_ll[n, g] += cw * math.log(val)
        unit_cells[n] = np.int64(math.floor(cells_f + 0.5))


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
