"""Dosage laws projected from the copying chain's emission-label pair posterior."""

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel

_BIN_TILE = 8


@kernel(overloads="f64[3], i64[1], f64[2], f32[3]", parallel=True, nogil=True, cache=True)
def _dosage_laws(masses, site_bin, probabilities, out):
    # The emission model's genotype law of an emission-label pair (painting.emissions._pair_bin_score): the two
    # homologues of one class share one latent allele (REF/REF 1 - x, ALT/ALT x), BACKGROUND (the last label) and
    # two different labels draw independently. At a called allele (x = 0 or 1) both forms are the same numbers.
    # Tile contiguous bins so masses[n, pair, b0:b1] is streamed stride-1 into L1-resident folded upper-triangle
    # buffers once per bin rather than striding across S^2 rows at every site.
    n_samples, _, n_bins = masses.shape
    n_sites = len(site_bin)
    labels = len(probabilities)
    if n_samples == 0 or n_sites == 0 or n_bins == 0 or labels == 0:
        return
    bin_counts = np.zeros(n_bins, dtype=np.int64)
    for s in range(n_sites):
        b = site_bin[s]
        if 0 <= b < n_bins:
            bin_counts[b] += 1
    bin_offsets = np.empty(n_bins + 1, dtype=np.int64)
    bin_offsets[0] = 0
    for b in range(n_bins):
        bin_offsets[b + 1] = bin_offsets[b] + bin_counts[b]
    cursor = np.empty(n_bins, dtype=np.int64)
    for b in range(n_bins):
        cursor[b] = bin_offsets[b]
    bin_sites = np.empty(bin_offsets[n_bins], dtype=np.int64)
    for s in range(n_sites):
        b = site_bin[s]
        if 0 <= b < n_bins:
            pos = cursor[b]
            bin_sites[pos] = s
            cursor[b] = pos + 1

    n_upper = labels * (labels - 1) // 2
    last_label = labels - 1
    for n in prange(n_samples):
        diag_m = np.empty((_BIN_TILE, labels), dtype=np.float64)
        sym_m = np.empty((_BIN_TILE, n_upper), dtype=np.float64)
        tot_m = np.empty(_BIN_TILE, dtype=np.float64)
        p = np.empty(labels, dtype=np.float64)
        q = np.empty(labels, dtype=np.float64)
        for b0 in range(0, n_bins, _BIN_TILE):
            b1 = b0 + _BIN_TILE
            if b1 > n_bins:
                b1 = n_bins
            if bin_offsets[b1] == bin_offsets[b0]:
                continue
            tb = b1 - b0
            for t in range(tb):
                tot_m[t] = 0.0
            u = 0
            for first in range(labels):
                row_d = first * labels + first
                for t in range(tb):
                    w = masses[n, row_d, b0 + t]
                    diag_m[t, first] = w
                    tot_m[t] += w
                for second in range(first + 1, labels):
                    row_a = first * labels + second
                    row_b = second * labels + first
                    for t in range(tb):
                        w = masses[n, row_a, b0 + t] + masses[n, row_b, b0 + t]
                        sym_m[t, u] = w
                        tot_m[t] += w
                    u += 1
            for t in range(tb):
                b = b0 + t
                s_lo = bin_offsets[b]
                s_hi = bin_offsets[b + 1]
                if s_lo == s_hi:
                    continue
                total = tot_m[t]
                if not (total > 0.0):
                    for idx in range(s_lo, s_hi):
                        s = bin_sites[idx]
                        bg = probabilities[last_label, s]
                        om = 1.0 - bg
                        out[n, s, 0] = np.float32(om * om)
                        out[n, s, 1] = np.float32(bg * bg)
                    continue
                for idx in range(s_lo, s_hi):
                    s = bin_sites[idx]
                    for i in range(labels):
                        x = probabilities[i, s]
                        p[i] = x
                        q[i] = 1.0 - x
                    ref = 0.0
                    alt = 0.0
                    for i in range(last_label):
                        w = diag_m[t, i]
                        ref += w * q[i]
                        alt += w * p[i]
                    w_bg = diag_m[t, last_label]
                    ref += w_bg * q[last_label] * q[last_label]
                    alt += w_bg * p[last_label] * p[last_label]
                    u = 0
                    for i in range(labels):
                        xi = p[i]
                        qi = q[i]
                        if qi == 0.0:
                            for j in range(i + 1, labels):
                                alt += sym_m[t, u] * p[j]
                                u += 1
                        elif xi == 0.0:
                            for j in range(i + 1, labels):
                                ref += sym_m[t, u] * q[j]
                                u += 1
                        else:
                            row_r = 0.0
                            row_a = 0.0
                            for j in range(i + 1, labels):
                                w = sym_m[t, u]
                                row_r += w * q[j]
                                row_a += w * p[j]
                                u += 1
                            ref += qi * row_r
                            alt += xi * row_a
                    # Divide directly by total instead of multiplying by 1.0 / total so subnormal totals cannot overflow.
                    out[n, s, 0] = np.float32(ref / total)
                    out[n, s, 1] = np.float32(alt / total)


@kernel(overloads="f64[3], i64[1], f64[2], f64[3]", parallel=True, nogil=True, cache=True)
def _dosage_laws_unnormalized(masses, site_bin, probabilities, out):
    """Unnormalized float64 (p0, p1, p2) per sample and site, preserving exact mass totals for calibration scoring."""
    n_samples, _, n_bins = masses.shape
    n_sites = len(site_bin)
    labels = len(probabilities)
    if n_samples == 0 or n_sites == 0 or n_bins == 0 or labels == 0:
        return
    bin_counts = np.zeros(n_bins, dtype=np.int64)
    for s in range(n_sites):
        b = site_bin[s]
        if 0 <= b < n_bins:
            bin_counts[b] += 1
    bin_offsets = np.empty(n_bins + 1, dtype=np.int64)
    bin_offsets[0] = 0
    for b in range(n_bins):
        bin_offsets[b + 1] = bin_offsets[b] + bin_counts[b]
    cursor = np.empty(n_bins, dtype=np.int64)
    for b in range(n_bins):
        cursor[b] = bin_offsets[b]
    bin_sites = np.empty(bin_offsets[n_bins], dtype=np.int64)
    for s in range(n_sites):
        b = site_bin[s]
        if 0 <= b < n_bins:
            pos = cursor[b]
            bin_sites[pos] = s
            cursor[b] = pos + 1

    n_upper = labels * (labels - 1) // 2
    last_label = labels - 1
    for n in prange(n_samples):
        diag_m = np.empty((_BIN_TILE, labels), dtype=np.float64)
        sym_m = np.empty((_BIN_TILE, n_upper), dtype=np.float64)
        tot_m = np.empty(_BIN_TILE, dtype=np.float64)
        p = np.empty(labels, dtype=np.float64)
        q = np.empty(labels, dtype=np.float64)
        for b0 in range(0, n_bins, _BIN_TILE):
            b1 = b0 + _BIN_TILE
            if b1 > n_bins:
                b1 = n_bins
            if bin_offsets[b1] == bin_offsets[b0]:
                continue
            tb = b1 - b0
            for t in range(tb):
                tot_m[t] = 0.0
            u = 0
            for first in range(labels):
                row_d = first * labels + first
                for t in range(tb):
                    w = masses[n, row_d, b0 + t]
                    diag_m[t, first] = w
                    tot_m[t] += w
                for second in range(first + 1, labels):
                    row_a = first * labels + second
                    row_b = second * labels + first
                    for t in range(tb):
                        w = masses[n, row_a, b0 + t] + masses[n, row_b, b0 + t]
                        sym_m[t, u] = w
                        tot_m[t] += w
                    u += 1
            for t in range(tb):
                b = b0 + t
                s_lo = bin_offsets[b]
                s_hi = bin_offsets[b + 1]
                if s_lo == s_hi:
                    continue
                total = tot_m[t]
                for idx in range(s_lo, s_hi):
                    s = bin_sites[idx]
                    for i in range(labels):
                        x = probabilities[i, s]
                        p[i] = x
                        q[i] = 1.0 - x
                    ref = 0.0
                    alt = 0.0
                    for i in range(last_label):
                        w = diag_m[t, i]
                        ref += w * q[i]
                        alt += w * p[i]
                    w_bg = diag_m[t, last_label]
                    ref += w_bg * q[last_label] * q[last_label]
                    alt += w_bg * p[last_label] * p[last_label]
                    u = 0
                    for i in range(labels):
                        xi = p[i]
                        qi = q[i]
                        if qi == 0.0:
                            for j in range(i + 1, labels):
                                alt += sym_m[t, u] * p[j]
                                u += 1
                        elif xi == 0.0:
                            for j in range(i + 1, labels):
                                ref += sym_m[t, u] * q[j]
                                u += 1
                        else:
                            row_r = 0.0
                            row_a = 0.0
                            for j in range(i + 1, labels):
                                w = sym_m[t, u]
                                row_r += w * q[j]
                                row_a += w * p[j]
                                u += 1
                            ref += qi * row_r
                            alt += xi * row_a
                    het = total - ref - alt
                    if het < 0.0:
                        het = 0.0
                    out[n, s, 0] = ref
                    out[n, s, 1] = het
                    out[n, s, 2] = alt


def dosage_laws(masses, site_bin, probabilities):
    """Store the two homozygote probabilities for every sample and selected site: the emission-label pair masses
    ``masses`` [N, S * S, B] averaged over each pair's genotype law under the painting's emission model (a repeated
    class shares one allele), ``probabilities`` [S, L] the labels' ALT probabilities with BACKGROUND last."""
    out = np.zeros((len(masses), len(site_bin), 2), dtype=np.float32)
    with bounded_team(len(masses)):
        _dosage_laws(
            np.ascontiguousarray(masses), np.ascontiguousarray(site_bin, dtype=np.int64),
            np.ascontiguousarray(probabilities), out,
        )
    return out


def unnormalized_dosage_laws(masses, site_bin, probabilities):
    """float64[N, L, 3] unnormalized (p0, p1, p2) per sample and site from emission-label pair masses."""
    out = np.zeros((len(masses), len(site_bin), 3), dtype=np.float64)
    with bounded_team(len(masses)):
        _dosage_laws_unnormalized(
            np.ascontiguousarray(masses), np.ascontiguousarray(site_bin, dtype=np.int64),
            np.ascontiguousarray(probabilities), out,
        )
    return out
