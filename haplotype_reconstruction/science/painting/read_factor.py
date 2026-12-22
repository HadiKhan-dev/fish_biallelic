"""Site count factors and scalar calibration for the painting read state."""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from ...core.kernels import kernel, overload_table
from ..shared.observation import misread_ordered

__all__ = ["swap_classes", "full_swap_classes", "pair_representatives", "unordered_pair_representatives"]


def swap_classes(minor: int) -> np.ndarray:
    """Class permutation exchanging homologues 1 and 2 (science.shared.reads.split_class_map's order)."""
    n_classes = 2 * minor + 3
    perm = np.arange(n_classes)
    for j in range(minor + 1):
        perm[1 + j] = minor + 2 + j
        perm[minor + 2 + j] = 1 + j
    return perm


def full_swap_classes(minor: int, width: int) -> np.ndarray:
    """int64[width]: homologue-swap permutation extended by the identity over any trailing foreign classes."""
    if width < 2 * minor + 3:
        return np.arange(width, dtype=np.int64)
    own = swap_classes(minor)
    return np.ascontiguousarray(np.concatenate((own, np.arange(len(own), width))), dtype=np.int64)


# Bins per work item of the structured read projections (dimension-only scheduling: no effect on any value; the bin
# correction's carry is a separate pass over (sample, pair), read_operator.carry_correction).
MATRIX_CHUNK_BINS = 64
_OVERLOADS = overload_table(
    {
        "_untempered_ratios": "f64[2], f64*9, f64[1], f64",
        "_compute_pair_representatives": (
            "f64[2], i64[1]*4, b, i64[2], b[2]",
            "f64[2], i64[1]:ro*2, i64[1]*2, b, i64[2], b[2]",
        ),
    }
)


@kernel(overloads=_OVERLOADS["_compute_pair_representatives"], cache=True, parallel=True, nogil=True)
def _compute_pair_representatives(alt, bin_starts, bin_stops, first_label, second_label, unordered, out_rep, out_swap):
    """Deduplicate label pairs with identical ALT profiles in each bin (ordered ``(g1, g2)`` or unordered ``{g1, g2}``).

    When ``unordered`` is True, canonicalises ``{min(g1, g2), max(g1, g2)}`` under a homologue-symmetric read chain
    and sets ``out_swap[u, b]`` whenever the pair's homologue order is reversed relative to its representative.
    """
    n_labels = alt.shape[0]
    n_pairs = len(first_label)
    for b in prange(len(bin_starts)):
        low = bin_starts[b]
        high = bin_stops[b]
        group = np.empty(n_labels, dtype=np.int64)
        # O(K * blen) deterministic fingerprint avoids O(K^2 * blen) prefix rescans when profiles differ late.
        hashes = np.empty(n_labels, dtype=np.uint64)
        for x in range(n_labels):
            hx = np.uint64(0x9E3779B97F4A7C15)
            for site in range(low, high):
                v = alt[x, site]
                if v == 0.0:
                    b_val = np.uint64(0)
                elif v == 1.0:
                    b_val = np.uint64(1)
                elif math.isfinite(v):
                    m_f, e_f = math.frexp(v)
                    b_val = np.uint64(np.int64(m_f * 4503599627370496.0)) ^ (
                        np.uint64(e_f + 2048) << np.uint64(52)
                    )
                else:
                    b_val = np.uint64(0x5555555555555555)
                hx = (hx ^ b_val) * np.uint64(0xBF58476D1CE4E5B9)
            hashes[x] = hx
        for x in range(n_labels):
            group[x] = x
            hx = hashes[x]
            for y in range(x):
                if group[y] != y or hashes[y] != hx:
                    continue
                equal = True
                for site in range(low, high):
                    if alt[x, site] != alt[y, site]:
                        equal = False
                        break
                if equal:
                    group[x] = y
                    break
        table = np.full((2, n_labels, n_labels), -1, dtype=np.int64)
        table_flip = np.zeros((2, n_labels, n_labels), dtype=np.int8)
        for u in range(n_pairs):
            x1 = first_label[u]
            x2 = second_label[u]
            same = 1 if (x1 == x2 and x1 < n_labels - 1) else 0
            g1 = group[x1]
            g2 = group[x2]
            if unordered and g1 > g2:
                lo, hi, flip = g2, g1, np.int8(1)
            else:
                lo, hi, flip = g1, g2, np.int8(0)
            rep = table[same, lo, hi]
            if rep < 0:
                table[same, lo, hi] = u
                table_flip[same, lo, hi] = flip
                out_rep[u, b] = u
                if unordered:
                    out_swap[u, b] = False
            else:
                out_rep[u, b] = rep
                if unordered:
                    out_swap[u, b] = flip != table_flip[same, lo, hi]


def _run_pair_representatives(alt, bin_starts, bin_stops, first, second, *, unordered: bool):
    n_pairs, n_bins = len(first), len(bin_starts)
    out_rep = np.empty((n_pairs, n_bins), dtype=np.int64)
    out_swap = np.empty((n_pairs, n_bins) if unordered else (0, 0), dtype=np.bool_)
    _compute_pair_representatives(
        np.ascontiguousarray(alt, dtype=np.float64),
        np.asarray(bin_starts, dtype=np.int64),
        np.asarray(bin_stops, dtype=np.int64),
        np.asarray(first, dtype=np.int64),
        np.asarray(second, dtype=np.int64),
        bool(unordered),
        out_rep,
        out_swap,
    )
    return out_rep, out_swap


def pair_representatives(alt, bin_starts, bin_stops, first, second):
    """int64[U, B]: ordered allele-group representative of each unordered pair ``(first, second)`` over bins."""
    return _run_pair_representatives(alt, bin_starts, bin_stops, first, second, unordered=False)[0]


def unordered_pair_representatives(alt, bin_starts, bin_stops, first, second):
    """(int64[U, B] representative, bool[U, B] swapped): canonical unordered allele-group representatives over bins."""
    return _run_pair_representatives(alt, bin_starts, bin_stops, first, second, unordered=True)


@kernel(overloads="f64[4], f64[3], i64*2, f64[2]", cache=True, inline="always", nogil=True)
def own_count_ratios(class_lik, law, sample, site, out):
    """Normalize each own genotype-configuration count law against the site's class law."""
    own = law.shape[2]
    for config in range(4):
        mean = 0.0
        for c in range(own):
            mean += law[site, sample, c] * class_lik[sample, site, config, c]
        for c in range(own):
            out[config, c] = class_lik[sample, site, config, c] / mean if mean > 0.0 else 1.0


@kernel(overloads="i64*2, f64*6", cache=True, inline="always", nogil=True)
def donor_ratio(config, allele, alt_count, depth, error, loss, expected, allele_misread=0.0):
    """GL-anchored count ratio for replacing an own base with an independent donor allele.

    The configuration indexes the recipient's observed alleles. The donor's physical allele passes through
    the same misread channel, followed by base error. Heterozygous configurations are donor-neutral.
    A carried named label bypasses this calculation and uses the own-law marginal."""
    if depth <= 0.0 or config == 1 or config == 2 or expected <= 0.0 or expected >= 1.0:
        return 1.0
    if allele_misread == 0.0 and allele == config // 2:
        return 1.0
    observed_alt = allele_misread + (1.0 - 2.0 * allele_misread) * allele
    donor = error + (1.0 - 2.0 * error) * observed_alt
    called = alt_count / depth
    return loss + (1.0 - loss) * (called * donor / expected + (1.0 - called) * (1.0 - donor) / (1.0 - expected))


@kernel(overloads="f64*2, b", cache=True, inline="always", nogil=True)
def configuration_weights(first, second, repeated_named):
    """Alleles of a repeated named label share a draw. BACKGROUND draws independently."""
    if repeated_named:
        return 1.0 - first, 0.0, 0.0, first
    return (1.0 - first) * (1.0 - second), (1.0 - first) * second, first * (1.0 - second), first * second


@kernel(overloads=_OVERLOADS["_untempered_ratios"], cache=True, inline="always", nogil=True)
def _untempered_ratios(kappa, g0, g1, g2, b_cohort, epsilon, w00, w01, w10, w11, out, allele_misread=0.0):
    """out[C] = the site's untempered GL-anchored read factor R(s) of a pair with configuration law (w00, w01, w10,
    w11), before tempering."""
    n_classes = out.shape[0]
    w00, w01, w10, w11 = misread_ordered(w00, w01, w10, w11, allele_misread)
    p_pair = w00 * g0 + (w01 + w10) * g1 + w11 * g2
    mixed = (1.0 - epsilon) * p_pair + epsilon * b_cohort
    for s in range(n_classes):
        out[s] = 0.0
    for config in range(4):
        wa = w00 if config == 0 else (w01 if config == 1 else (w10 if config == 2 else w11))
        if wa == 0.0:
            continue
        la = g0 if config == 0 else (g2 if config == 3 else g1)
        for s in range(n_classes):
            out[s] += wa * la * kappa[config, s]
    for s in range(n_classes):
        out[s] = ((1.0 - epsilon) * out[s] + epsilon * b_cohort) / mixed if mixed > 0.0 else 1.0
