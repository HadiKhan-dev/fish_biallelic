"""Sibling support, local dosage signatures, and edge-model feature schema."""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    D_DONOR_CHANGES,
    D_DONOR_HOMO,
    D_FORCED_EXCHANGES,
    D_IDENTICAL,
    D_INCOMPATIBLE,
    D_KNOWN,
    D_LONGEST_TRACT,
    H_SCALE,
)
from .scan import EXTRA

_SIGNATURE_NAMES: tuple[str, ...] = (
    "obs_fraction",
    "unique_genotype_rate",
    "low_freq_genotype_weight",
    "genotype_freq_mean",
    "genotype_freq_sq_mean",
    "low_allele_rarity_weight",
    "private_allele_rate",
    "min_allele_freq_mean",
    "max_allele_freq_mean",
    "homozygosity_rate",
    "panel_allele_entropy",
    "panel_allele_hhi",
    "genotype_deficit_mean",
    "genotype_deficit_sq_mean",
    "unique_genotype_rarity_mean",
    "smoothed_genotype_freq",
    "log_genotype_enrichment",
    "het_genotype_freq_mean",
)
_PEER_NAMES: tuple[str, ...] = (
    "peer_conflict_mean",
    "peer_identical_mean",
    "peer_close_mean",
    "peer_conflict_sq_mean",
    "peer_identical_sq_mean",
    "peer_close_sq_mean",
    "peer_coverage_mean",
    "peer_conflict_max",
    "peer_identical_max",
    "peer_close_max",
    "peer_exchanges_mean",
    "max_reverse_changes_per_contig",
)
# Authoritative feature names for columns 0..90 of `_describe_core` entering `sib.npz` (col 91 is gate only).
# 7 zero-split features pruned in schema v3 (A26-13): obs_fraction, peer_coverage_mean, eligible_peer_close_mean,
# top_coverage, top_exposed, top_peer_coverage_mean, top_peer_exchanges_mean.
_SIB_PRUNED = frozenset(
    {
        "obs_fraction",
        "peer_coverage_mean",
        "eligible_peer_close_mean",
        "top_coverage",
        "top_exposed",
        "top_peer_coverage_mean",
        "top_peer_exchanges_mean",
    }
)
NAMES: tuple[str, ...] = tuple(
    name
    for name in (
        _SIGNATURE_NAMES
        + _PEER_NAMES
        + tuple(f"panel_mean_{name}" for name in _SIGNATURE_NAMES)
        + tuple(f"panel_max_{name}" for name in _PEER_NAMES)
        + (
            "scaled_contigs",
            "panel_mean_max_reverse_changes",
            "panel_mean_peer_conflict",
            "panel_mean_peer_identical",
            "panel_mean_peer_close",
            "best_peer_rate",
            "second_peer_rate",
            "max_peer_close_support",
            "weighted_peer_close_support",
            "min_peer_dispersed_conflict",
            "panel_isolation_mean",
            "top_conflict",
            "top_dispersed_conflict",
            "top_longest_tract",
            "top_identical",
            "top_donor_homo",
            "top_donor_changes",
            "top_change_diff",
            "top_exchanges",
            "top_reverse_exchanges",
            "top_exchange_diff",
            "top_close",
        )
        + tuple(f"top_{name}" for name in _PEER_NAMES)
        + ("panel_max_low_freq_genotype_weight",)
    )
    if name not in _SIB_PRUNED
)
assert len(NAMES) == 91 and len(set(NAMES)) == 91

# Authoritative feature names for the 77-column partial-link descriptor entering `edge.npz`.
# 4 zero-split features pruned in schema v3 (A26-13): free_reverse, pair_coverage, single_coverage, single_changes.
EDGE_NAMES: tuple[str, ...] = tuple(name for name in EXTRA if name != "free_reverse") + (
    "pair_error",
    "pair_gap",
    "pair_reverse",
    "pair_longest_tract",
    "panel_mass",
    "panel_het",
    "panel_unexplained",
    "panel_error",
    "pair_novelty",
    "pair_exchange_diff",
    "opportunity",
    "coparent_conflict",
    "coparent_vote",
    "pair_family_votes",
    "pair_min_novelty",
    "panel_mean_novelty",
    "single_error",
    "single_tract",
    "single_identical",
    "single_exposed",
    "single_exchanges",
    "single_rev_exchanges",
    "single_change_diff",
    "single_change_ratio",
    "single_family_votes",
    "single_score",
    "single_runner",
    "single_reverse_score",
    "single_exchange_diff",
    "n_contigs_scaled",
    "child_flat",
    "donor_flat",
    "donor_reuse",
    "panel_max_flat",
    "donor_pair_mass",
    "donor_single_mass",
    "child_pair_mass",
    "child_single_mass",
    "donor_depth",
    "child_depth",
    "donor_offspring_scaled",
    "donor_solitary_scaled",
    "panel_partial_mean",
    "complement_residual",
    "complement_callable",
    "pair_rank_score",
    "zero_rank_score",
    "single_rank_score",
    "donor_in_best_pair",
    "complement_spread",
)
assert len(EDGE_NAMES) == 77 and len(set(EDGE_NAMES)) == 77


_DENSE_SIGNATURE_LIMIT = 256


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _accum_signature_moments(m0, x, y, copies, cx, cy, m, norm, diversity, concentration):
    freq = copies * norm
    saturation = (cx - 1 - int(x == y)) * norm * 0.5
    low = (cy - 1 - int(x == y)) * norm * 0.5
    rarity = min(saturation, low)
    m0[0] += 1
    m0[1] += int(copies == 0)
    m0[2] += math.exp(-20.0 * freq)
    m0[3] += freq
    m0[4] += freq * freq
    m0[5] += math.exp(-20.0 * rarity)
    m0[6] += int(rarity <= 0)
    m0[7] += rarity
    m0[8] += max(saturation, low)
    m0[9] += int(x == y)
    m0[10] += diversity
    m0[11] += concentration
    expected = saturation * low * (1.0 if x == y else 2.0)
    deficit = max(0.0, expected - freq)
    m0[12] += deficit
    m0[13] += deficit**2
    m0[14] += int(copies == 0) * rarity
    m0[15] += (1 + copies) / (1.0 + m)
    m0[16] += math.log((1.0 + copies) / (1.0 + (m - 1) * expected))
    m0[17] += int(x != y) * freq


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _search_sorted(arr, length, target):
    lo = 0
    hi = length - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v == target:
            return mid
        if v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _signatures_range(r, b_lo, b_hi, k, out):
    """Accumulate signature moments over bin slice ``[b_lo, b_hi)`` using sparse touched-pair clearing."""
    n = r.shape[0]
    if k <= _DENSE_SIGNATURE_LIMIT:
        pairs = np.zeros((k, k), np.int32)
        count = np.zeros(k, np.int32)
        touched_lo = np.empty(n, np.int16)
        touched_hi = np.empty(n, np.int16)
        # For a simple sibship, apparent donor genotypes may be depleted or
        # over-represented relative to the otherwise common segregating products.
        for j in range(b_lo, b_hi):
            count.fill(0)
            m = 0
            n_tp = 0
            for i in range(n):
                x = r[i, j, 0]
                y = r[i, j, 1]
                if x < 0 or y < 0:
                    continue
                lo_v = x if x <= y else y
                hi_v = y if x <= y else x
                m += 1
                prev = pairs[lo_v, hi_v]
                if prev == 0:
                    touched_lo[n_tp] = lo_v
                    touched_hi[n_tp] = hi_v
                    n_tp += 1
                pairs[lo_v, hi_v] = prev + 1
                count[x] += 1
                count[y] += 1
            if m >= 3:
                norm = 1.0 / (m - 1.0)
                diversity = 0.0
                concentration = 0.0
                inv_2m = 1.0 / (2.0 * m)
                for q in range(k):
                    cq = count[q]
                    if cq > 0:
                        p = cq * inv_2m
                        diversity -= p * math.log(p)
                        concentration += p * p
                for i in range(n):
                    x = r[i, j, 0]
                    y = r[i, j, 1]
                    if x < 0 or y < 0:
                        continue
                    lo_v = x if x <= y else y
                    hi_v = y if x <= y else x
                    copies = pairs[lo_v, hi_v] - 1
                    _accum_signature_moments(
                        out[i], x, y, copies, count[x], count[y], m, norm, diversity, concentration
                    )
            for t in range(n_tp):
                pairs[touched_lo[t], touched_hi[t]] = 0
    else:
        # Sort-based sparse fallback when raw-label width exceeds _DENSE_SIGNATURE_LIMIT (O(N) RAM, O(B N log N) time).
        alleles = np.empty(2 * n, np.int32)
        u_allele = np.empty(2 * n, np.int32)
        u_acnt = np.empty(2 * n, np.int32)
        pair_keys = np.empty(n, np.int64)
        u_pkey = np.empty(n, np.int64)
        u_pcnt = np.empty(n, np.int32)
        for j in range(b_lo, b_hi):
            m = 0
            for i in range(n):
                x = r[i, j, 0]
                y = r[i, j, 1]
                if x < 0 or y < 0:
                    continue
                lo_lbl = x if x <= y else y
                hi_lbl = y if x <= y else x
                pair_keys[m] = (np.int64(lo_lbl) << 16) | np.int64(hi_lbl)
                alleles[2 * m] = x
                alleles[2 * m + 1] = y
                m += 1
            if m < 3:
                continue
            m2 = 2 * m
            alleles[:m2].sort(kind="mergesort")
            na = 0
            idx = 0
            while idx < m2:
                val = alleles[idx]
                nxt = idx + 1
                while nxt < m2 and alleles[nxt] == val:
                    nxt += 1
                u_allele[na] = val
                u_acnt[na] = nxt - idx
                na += 1
                idx = nxt
            pair_keys[:m].sort(kind="mergesort")
            np_u = 0
            idx = 0
            while idx < m:
                pk = pair_keys[idx]
                nxt = idx + 1
                while nxt < m and pair_keys[nxt] == pk:
                    nxt += 1
                u_pkey[np_u] = pk
                u_pcnt[np_u] = nxt - idx
                np_u += 1
                idx = nxt
            norm = 1.0 / (m - 1.0)
            diversity = 0.0
            concentration = 0.0
            inv_2m = 1.0 / (2.0 * m)
            for q in range(na):
                p = u_acnt[q] * inv_2m
                diversity -= p * math.log(p)
                concentration += p * p
            for i in range(n):
                x = r[i, j, 0]
                y = r[i, j, 1]
                if x < 0 or y < 0:
                    continue
                lo_lbl = x if x <= y else y
                hi_lbl = y if x <= y else x
                pk = (np.int64(lo_lbl) << 16) | np.int64(hi_lbl)
                copies = u_pcnt[_search_sorted(u_pkey, np_u, pk)] - 1
                cx = u_acnt[_search_sorted(u_allele, na, x)]
                cy = u_acnt[_search_sorted(u_allele, na, y)]
                _accum_signature_moments(
                    out[i], x, y, copies, cx, cy, m, norm, diversity, concentration
                )


@kernel(overloads=OVERLOADS["cluster.signatures"], cache=True, nogil=True, parallel=True)
def signatures(r):
    n, b, _ = r.shape
    moments = np.zeros((n, 18))
    if b == 0 or n == 0:
        return moments
    k = max(1, int(np.max(r)) + 1)
    max_chunks = max(1, (16 * 1024 * 1024) // max(1, n * 18 * 8))
    n_chunks = 1 if b < 64 else min(16, min(max_chunks, b // 16))
    if n_chunks <= 1:
        _signatures_range(r, 0, b, k, moments)
    else:
        part = np.zeros((n_chunks, n, 18), dtype=np.float64)
        for ch in prange(n_chunks):
            b_lo = (ch * b) // n_chunks
            b_hi = ((ch + 1) * b) // n_chunks
            _signatures_range(r, b_lo, b_hi, k, part[ch])
        for i in prange(n):
            for ch in range(n_chunks):
                for m_col in range(18):
                    moments[i, m_col] += part[ch, i, m_col]
    for i in prange(n):
        denom = moments[i, 0] if moments[i, 0] > 1.0 else 1.0
        for m_col in range(1, 18):
            moments[i, m_col] /= denom
        moments[i, 0] /= b
    return moments


@kernel(overloads=OVERLOADS["cluster._describe_core"], cache=True, nogil=True, parallel=True)
def _describe_core(d, m, h, b):
    n = len(m)
    z = np.zeros((n, 92))
    if b == 0 or n == 0 or h <= 0:
        return z
    x = np.zeros((n, 12))
    denom_n = max(1, n - 1)
    for i in prange(n):
        maxchg = 0.0
        s0 = s1 = s2 = s3 = s4 = s5 = s6 = s10 = 0.0
        m7 = m8 = m9 = 0.0
        for j in range(n):
            if i == j:
                continue
            v = d[i, j, D_KNOWN]
            mv = max(1, v)
            coverage = v / b
            conflict = d[i, j, D_INCOMPATIBLE] / mv
            q4 = d[i, j, D_IDENTICAL] / mv
            q9 = d[i, j, D_FORCED_EXCHANGES] / h
            q10 = d[j, i, D_FORCED_EXCHANGES] / h
            q12 = math.exp(-40.0 * conflict) * coverage
            maxchg = max(maxchg, d[j, i, D_DONOR_CHANGES])
            s0 += conflict
            s1 += q4
            s2 += q12
            s3 += conflict * conflict
            s4 += q4 * q4
            s5 += q12 * q12
            s6 += coverage
            if conflict > m7:
                m7 = conflict
            if q4 > m8:
                m8 = q4
            if q12 > m9:
                m9 = q12
            s10 += q9 + q10
        x[i, 0] = s0 / denom_n
        x[i, 1] = s1 / denom_n
        x[i, 2] = s2 / denom_n
        x[i, 3] = s3 / denom_n
        x[i, 4] = s4 / denom_n
        x[i, 5] = s5 / denom_n
        x[i, 6] = s6 / denom_n
        x[i, 7] = m7
        x[i, 8] = m8
        x[i, 9] = m9
        x[i, 10] = s10 / denom_n
        x[i, 11] = maxchg / h
    allmean = m.sum(axis=0) / n
    xmax = np.empty(12)
    for k in range(12):
        xmax[k] = np.max(x[:, k])
    xmean0 = np.mean(x[:, 0])
    xmean1 = np.mean(x[:, 1])
    xmean2 = np.mean(x[:, 2])
    xmean9_clamped = min(1.0, max(0.0, 1.0 - np.mean(x[:, 9])))
    xmean11 = np.mean(x[:, 11])
    max_m2 = np.max(m[:, 2])
    for i in prange(n):
        for k in range(1, 18):
            z[i, k - 1] = m[i, k]
        for k in range(6):
            z[i, 17 + k] = x[i, k]
        for k in range(7, 12):
            z[i, 16 + k] = x[i, k]
        for k in range(18):
            z[i, 28 + k] = allmean[k]
        for k in range(12):
            z[i, 46 + k] = xmax[k]
        z[i, 58] = h / (h + H_SCALE)
        z[i, 59] = xmean11
        z[i, 60] = xmean0
        z[i, 61] = xmean1
        z[i, 62] = xmean2
        best = 2.0
        second = 2.0
        top = -1
        weak = 0.0
        near = 0.0
        support = 0.0
        least = 1.0
        gate = 1.0
        for j in range(n):
            if i == j:
                continue
            v = d[i, j, D_KNOWN]
            coverage = v / b
            cov_gate = -math.expm1(-50.0 * coverage)
            if cov_gate < gate:
                gate = cov_gate
            # Small cost at low coverage. Ties are compared symmetrically.
            value = (d[i, j, D_INCOMPATIBLE] + 0.5) / (v + 1.0)
            if value < best:
                second = best
                best = value
                top = j
            elif value < second:
                second = value
            q1 = (d[i, j, D_INCOMPATIBLE] - d[i, j, D_LONGEST_TRACT]) / b
            conflict = d[i, j, D_INCOMPATIBLE] / max(1, v)
            q12 = math.exp(-40.0 * conflict) * coverage
            least = min(least, q1)
            xj2 = x[j, 2]
            weak = max(weak, q12 * xj2)
            near += q12
            support += q12 * xj2
        z[i, 63] = best
        z[i, 64] = second
        z[i, 65] = weak
        z[i, 66] = support / max(0.01, near)
        z[i, 67] = least
        z[i, 68] = xmean9_clamped
        if top >= 0:
            # Tie-invariant Boltzmann/softmax average over peers (D09-11):
            # matches top peer when well-separated while remaining smooth and permutation-invariant
            # across exact ties and peer swaps instead of zeroing 21 features at best == second.
            w_tot = 0.0
            for j in range(n):
                if i == j:
                    continue
                v = d[i, j, D_KNOWN]
                value = (d[i, j, D_INCOMPATIBLE] + 0.5) / (v + 1.0)
                diff_v = value - best
                if diff_v > 0.1:
                    continue
                wj = math.exp(-500.0 * diff_v)
                w_tot += wj
                mv = max(1, v)
                coverage = v / b
                conflict = d[i, j, D_INCOMPATIBLE] / mv
                q9 = d[i, j, D_FORCED_EXCHANGES] / h
                q10 = d[j, i, D_FORCED_EXCHANGES] / h
                z[i, 69] += wj * conflict
                z[i, 70] += wj * ((d[i, j, D_INCOMPATIBLE] - d[i, j, D_LONGEST_TRACT]) / b)
                z[i, 71] += wj * (d[i, j, D_LONGEST_TRACT] / mv)
                z[i, 72] += wj * (d[i, j, D_IDENTICAL] / mv)
                z[i, 73] += wj * (d[i, j, D_DONOR_HOMO] / mv)
                z[i, 74] += wj * (d[i, j, D_DONOR_CHANGES] / h)
                z[i, 75] += wj * ((d[j, i, D_DONOR_CHANGES] - d[i, j, D_DONOR_CHANGES]) / h)
                z[i, 76] += wj * q9
                z[i, 77] += wj * q10
                z[i, 78] += wj * (q9 - q10)
                z[i, 79] += wj * (math.exp(-40.0 * conflict) * coverage)
                for k in range(6):
                    z[i, 80 + k] += wj * x[j, k]
                for k in range(7, 10):
                    z[i, 79 + k] += wj * x[j, k]
                z[i, 89] += wj * x[j, 11]
            if w_tot > 0.0:
                inv_w = 1.0 / w_tot
                for col in range(69, 90):
                    z[i, col] *= inv_w
        z[i, 90] = max_m2
        z[i, 91] = gate if top >= 0 else 0.0
    return z
