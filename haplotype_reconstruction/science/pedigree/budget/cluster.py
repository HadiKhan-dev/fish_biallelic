"""Sibling support, local dosage signatures, and edge-model feature schema."""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import EVIDENCE, OVERLOADS
from .parameters import (
    D_DONOR_CHANGES,
    D_DONOR_HOMO,
    D_FORCED_EXCHANGES,
    D_IDENTICAL,
    D_INCOMPATIBLE,
    D_KNOWN,
    D_LONGEST_TRACT,
    H_SCALE,
    RECURRENCE_DRAWS,
)
from .scan import EXTRA
from .similarity import conflict, match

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
# The first 87 columns enter the sibling model. The final column is the gate.
# Features without a fitted split (A26-13).
_SIB_PRUNED = frozenset(
    {
        "obs_fraction",
        "peer_conflict_sq_mean",
        "peer_coverage_mean",
        "eligible_peer_close_mean",
        "top_coverage",
        "top_exposed",
        "top_peer_close_mean",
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
            "top_reverse_exchanges",
            "top_exchange_diff",
        )
        + tuple(f"top_{name}" for name in _PEER_NAMES)
        + ("panel_max_low_freq_genotype_weight",)
    )
    if name not in _SIB_PRUNED
)
assert len(NAMES) == 87 and len(set(NAMES)) == 87

# Authoritative feature names for the 74-column partial-link descriptor entering `edge.npz`.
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
assert len(EDGE_NAMES) == 74 and len(set(EDGE_NAMES)) == 74


# The fitted sibling model still consumes the original 18 statistics.
RECURRENCE_COLUMN = 18
OPPORTUNITY_COLUMN = RECURRENCE_COLUMN + 1
_MOMENTS = OPPORTUNITY_COLUMN + 1


@kernel(overloads=f"i16[3], {EVIDENCE}, i64*3, f64[2]", cache=True, nogil=True)
def _signatures_range(r, evidence, b_lo, b_hi, width, out):
    """Expected copy counts and uniqueness excluding the focal sample.

    For a shared threshold, no permissive peer requires *every* peer to
    conflict. Estimate copies by summing affirmative matches instead.
    Raw genotype keys group repeated lookups only.
    """
    n = r.shape[0]
    offsets, widths, u, q = evidence
    count = np.zeros(width, np.int32)
    index = np.full((width, width), -1, np.int32)
    first = np.empty(n, np.int16)
    second = np.empty(n, np.int16)
    mult = np.empty(n, np.int32)
    moment = np.empty((n, _MOMENTS))
    for k in range(b_lo, b_hi):
        offset, size = offsets[k], widths[k]
        count.fill(0)
        m = groups = 0
        for i in range(n):
            a, b = r[i, k, 0], r[i, k, 1]
            if min(a, b) < 0 or min(match(evidence, k, a, a), match(evidence, k, b, b)) <= 0.0:
                continue
            x, y = min(a, b), max(a, b)
            pos = index[x, y]
            if pos < 0:
                index[x, y] = groups
                pos = groups
                first[pos], second[pos] = x, y
                mult[pos] = 0
                groups += 1
            mult[pos] += 1
            count[x] += 1
            count[y] += 1
            m += 1
        if m >= 3:
            norm = 1.0 / (m - 1.0)
            inv = 1.0 / (2.0 * m)
            diversity = concentration = 0.0
            for x in range(evidence[1][k]):
                if not count[x]:
                    continue
                similarity = 0.0
                for y in range(evidence[1][k]):
                    if count[y]:
                        similarity += count[y] * match(evidence, k, x, y)
                # Conditional on observing this allele. A self comparison
                # contains every callable site shared with any other allele.
                probability = similarity * inv / match(evidence, k, x, x)
                diversity -= count[x] * inv * math.log(probability)
                concentration += count[x] * inv * probability
            for g in range(groups):
                x, y = first[g], second[g]
                cx = cy = copies = recurrent = opportunity = 0.0
                x0, y0 = offset + x * size, offset + y * size
                px = q[x0 + x] - u[x0 + x]
                py = q[y0 + y] - u[y0 + y]
                unique = min(px, py)
                for h in range(groups):
                    # Index equality only removes the one focal observation.
                    other = mult[h] - int(g == h)
                    if not other:
                        continue
                    a, b = first[h], second[h]
                    dx, ex = u[x0 + a], u[x0 + b]
                    dy, ey = u[y0 + a], u[y0 + b]
                    xa, xb = q[x0 + a] - dx, q[x0 + b] - ex
                    ya, yb = q[y0 + a] - dy, q[y0 + b] - ey
                    cx += other * (xa + xb)
                    cy += other * (ya + yb)
                    agreement = max(min(xa, yb), min(xb, ya))
                    copies += other * agreement
                    # Apply repeated support to each unordered genotype match first.
                    # Weak agreements with different peers cannot reinforce one another.
                    recurrent += other * agreement ** RECURRENCE_DRAWS
                    # Use the same unordered comparison for callability. Partial
                    # overlap supplies less evidence even for an identical pair.
                    callable_mass = max(
                        min(q[x0 + a], q[y0 + b]), min(q[x0 + b], q[y0 + a])
                    )
                    opportunity += other * callable_mass ** RECURRENCE_DRAWS
                    unique = min(unique, max(dx, ey), max(ex, dy))
                    px = min(px, dx, ex)
                    py = min(py, dy, ey)
                freq = copies * norm
                left = cx * norm * 0.5
                right = cy * norm * 0.5
                rarity = min(left, right)
                homo = match(evidence, k, x, y)
                het = conflict(evidence, k, x, y)
                expected = left * right * (homo + 2.0 * het)
                deficit = max(0.0, expected - freq)
                v = moment[g]
                v[0] = 1.0
                v[1] = unique
                v[2] = math.exp(-20.0 * freq)
                v[3] = freq
                v[4] = freq * freq
                v[5] = math.exp(-20.0 * rarity)
                v[6] = max(px, py)
                v[7] = rarity
                v[8] = max(left, right)
                v[9] = homo
                v[10] = diversity
                v[11] = concentration
                v[12] = deficit
                v[13] = deficit**2
                v[14] = unique * rarity
                v[15] = (1 + copies) / (1.0 + m)
                v[16] = math.log((1.0 + copies) / (1.0 + (m - 1) * expected))
                v[17] = het * freq
                v[RECURRENCE_COLUMN] = recurrent * norm
                v[OPPORTUNITY_COLUMN] = opportunity * norm
            for i in range(n):
                a, b = r[i, k, 0], r[i, k, 1]
                if min(a, b) >= 0:
                    pos = index[min(a, b), max(a, b)]
                    if pos >= 0:
                        for col in range(_MOMENTS):
                            out[i, col] += moment[pos, col]
        for g in range(groups):
            index[first[g], second[g]] = -1


@kernel(overloads=OVERLOADS["cluster.signatures"], cache=True, nogil=True, parallel=True)
def signatures(r, evidence):
    """Sibling inputs followed by whole-genotype recurrence and its opportunity."""
    n, b, _ = r.shape
    moments = np.zeros((n, _MOMENTS))
    if b == 0 or n == 0:
        return moments
    k = max(1, int(np.max(evidence[1])))
    max_chunks = max(1, (16 * 1024 * 1024) // max(1, n * _MOMENTS * 8))
    n_chunks = 1 if b < 64 else min(16, min(max_chunks, b // 16))
    if n_chunks <= 1:
        _signatures_range(r, evidence, np.int64(0), b, k, moments)
    else:
        part = np.zeros((n_chunks, n, _MOMENTS), dtype=np.float64)
        for ch in prange(n_chunks):
            b_lo = (ch * b) // n_chunks
            b_hi = ((ch + 1) * b) // n_chunks
            _signatures_range(r, evidence, np.int64(b_lo), np.int64(b_hi), k, part[ch])
        for i in prange(n):
            for ch in range(n_chunks):
                for m_col in range(_MOMENTS):
                    moments[i, m_col] += part[ch, i, m_col]
    for i in prange(n):
        denom = moments[i, 0] if moments[i, 0] > 1.0 else 1.0
        for m_col in range(1, _MOMENTS):
            moments[i, m_col] /= denom
        moments[i, 0] /= b
    return moments


@kernel(overloads=OVERLOADS["cluster._describe_core"], cache=True, nogil=True, parallel=True)
def _describe_core(d, m, h, b):
    n = len(m)
    z = np.zeros((n, 88))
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
        for col, k in enumerate((0, 1, 2, 4, 5)):
            z[i, 17 + col] = x[i, k]
        for k in range(7, 12):
            z[i, 15 + k] = x[i, k]
        for k in range(18):
            z[i, 27 + k] = allmean[k]
        for k in range(12):
            z[i, 45 + k] = xmax[k]
        z[i, 57] = h / (h + H_SCALE)
        z[i, 58] = xmean11
        z[i, 59] = xmean0
        z[i, 60] = xmean1
        z[i, 61] = xmean2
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
        z[i, 62] = best
        z[i, 63] = second
        z[i, 64] = weak
        z[i, 65] = support / max(0.01, near)
        z[i, 66] = least
        z[i, 67] = xmean9_clamped
        if top >= 0:
            # Tie-invariant Boltzmann/softmax average over peers (D09-11):
            # matches top peer when well-separated while remaining smooth and permutation-invariant
            # across exact ties and peer swaps instead of zeroing 18 features at best == second.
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
                conflict = d[i, j, D_INCOMPATIBLE] / mv
                q9 = d[i, j, D_FORCED_EXCHANGES] / h
                q10 = d[j, i, D_FORCED_EXCHANGES] / h
                z[i, 68] += wj * conflict
                z[i, 69] += wj * ((d[i, j, D_INCOMPATIBLE] - d[i, j, D_LONGEST_TRACT]) / b)
                z[i, 70] += wj * (d[i, j, D_LONGEST_TRACT] / mv)
                z[i, 71] += wj * (d[i, j, D_IDENTICAL] / mv)
                z[i, 72] += wj * (d[i, j, D_DONOR_HOMO] / mv)
                z[i, 73] += wj * (d[i, j, D_DONOR_CHANGES] / h)
                z[i, 74] += wj * ((d[j, i, D_DONOR_CHANGES] - d[i, j, D_DONOR_CHANGES]) / h)
                z[i, 75] += wj * q10
                z[i, 76] += wj * (q9 - q10)
                for col, k in enumerate((0, 1, 3, 4, 5, 7, 8, 9, 11)):
                    z[i, 77 + col] += wj * x[j, k]
            if w_tot > 0.0:
                inv_w = 1.0 / w_tot
                for col in range(68, 86):
                    z[i, col] *= inv_w
        z[i, 86] = max_m2
        z[i, 87] = gate if top >= 0 else 0.0
    return z
