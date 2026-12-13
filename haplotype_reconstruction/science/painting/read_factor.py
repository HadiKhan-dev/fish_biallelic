"""Site count factors and scalar calibration for the painting read state."""

from __future__ import annotations

import numpy as np
from numba import prange, types

from ...core.kernels import kernel
from ..shared.observation import misread_ordered

__all__ = ["swap_classes", "pair_representatives", "unordered_pair_representatives"]


def swap_classes(minor: int) -> np.ndarray:
    """Class permutation exchanging homologues 1 and 2 (science.shared.reads.split_class_map's order)."""
    n_classes = 2 * minor + 3
    perm = np.arange(n_classes)
    for j in range(minor + 1):
        perm[1 + j] = minor + 2 + j
        perm[minor + 2 + j] = 1 + j
    return perm


_I1 = types.Array(types.int64, 1, "C")
_B2 = types.Array(types.boolean, 2, "C")
_F1 = types.Array(types.float64, 1, "C")
_F2 = types.Array(types.float64, 2, "C")
_F3 = types.Array(types.float64, 3, "C")
_F4 = types.Array(types.float64, 4, "C")
_I2 = types.Array(types.int64, 2, "C")
_I1R = types.Array(types.int64, 1, "C", readonly=True)
# Bins per work item of the structured read projections (dimension-only scheduling: no effect on any value; the bin
# correction's carry is a separate pass over (sample, pair), read_operator.carry_correction).
MATRIX_CHUNK_BINS = 64
_OVERLOADS = {
    "_untempered_ratios": ((_F2, types.float64, types.float64, types.float64, types.float64, types.float64,
                            types.float64, types.float64, types.float64, types.float64, _F1, types.float64),),
    "_pair_representatives": (
        (_F2, _I1, _I1, _I1, _I1, _I2),
        (_F2, _I1R, _I1R, _I1, _I1, _I2),
    ),
    "_unordered_pair_representatives": (
        (_F2, _I1, _I1, _I1, _I1, _I2, _B2),
        (_F2, _I1R, _I1R, _I1, _I1, _I2, _B2),
    ),
}


@kernel(overloads=_OVERLOADS["_pair_representatives"], cache=True, parallel=True, nogil=True)
def _pair_representatives(alt, bin_starts, bin_stops, first_label, second_label, out):
    """out[U, B]: per bin, the first unordered pair whose read matrix equals this pair's by construction: the same
    ALT probabilities of its first label and of its second label at every site of the bin, and the same 'one named
    class' flag (x1 == x2, not BACKGROUND). A pair's factors depend on the labels only through these, so pairs with
    one representative share the same own-class bin product, before the correction from each pair's carried law."""
    n_labels = alt.shape[0]
    n_pairs = len(first_label)
    for b in prange(len(bin_starts)):
        low = bin_starts[b]
        high = bin_stops[b]
        group = np.empty(n_labels, dtype=np.int64)          # the first label with this label's ALT values in the bin
        for x in range(n_labels):
            group[x] = x
            for y in range(x):
                if group[y] != y:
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
        for u in range(n_pairs):
            x1 = first_label[u]
            x2 = second_label[u]
            same = 1 if (x1 == x2 and x1 < n_labels - 1) else 0
            g1 = group[x1]
            g2 = group[x2]
            if table[same, g1, g2] < 0:
                table[same, g1, g2] = u
            out[u, b] = table[same, g1, g2]


def pair_representatives(alt, bin_starts, bin_stops, first, second):
    """int64[U, B]: _pair_representatives of the unordered pairs (first, second) over the bins."""
    out = np.empty((len(first), len(bin_starts)), dtype=np.int64)
    _pair_representatives(np.ascontiguousarray(alt, dtype=np.float64), np.asarray(bin_starts, dtype=np.int64),
                          np.asarray(bin_stops, dtype=np.int64), np.asarray(first, dtype=np.int64),
                          np.asarray(second, dtype=np.int64), out)
    return out


@kernel(overloads=_OVERLOADS["_unordered_pair_representatives"], cache=True, parallel=True, nogil=True)
def _unordered_pair_representatives(alt, bin_starts, bin_stops, first_label, second_label, out_rep, out_swap):
    """(out_rep int64[U, B], out_swap bool[U, B]): canonicalize unordered allele-group pairs {g1, g2}.

    Under a homologue-symmetric read chain (ReadEmissionBuilder), swapping the two haplotypes' allele profiles
    exchanges homologues 1 and 2, so M_{(q, p)}[i, j] = M_{(p, q)}[perm[i], perm[j]] with identical log scale.
    Deduplicating on canonical {min(g1, g2), max(g1, g2)} cuts C^3 bin-matrix compilation by up to 2x while
    recording ``out_swap[u, b]`` when the pair's homologue order is reversed relative to its representative.
    """
    n_labels = alt.shape[0]
    n_pairs = len(first_label)
    for b in prange(len(bin_starts)):
        low = bin_starts[b]
        high = bin_stops[b]
        group = np.empty(n_labels, dtype=np.int64)
        for x in range(n_labels):
            group[x] = x
            for y in range(x):
                if group[y] != y:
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
            if g1 <= g2:
                lo, hi, flip = g1, g2, np.int8(0)
            else:
                lo, hi, flip = g2, g1, np.int8(1)
            if table[same, lo, hi] < 0:
                table[same, lo, hi] = u
                table_flip[same, lo, hi] = flip
                out_rep[u, b] = u
                out_swap[u, b] = False
            else:
                out_rep[u, b] = table[same, lo, hi]
                out_swap[u, b] = flip != table_flip[same, lo, hi]


def unordered_pair_representatives(alt, bin_starts, bin_stops, first, second):
    """(int64[U, B] representative, bool[U, B] swapped): _unordered_pair_representatives over bins."""
    out_rep = np.empty((len(first), len(bin_starts)), dtype=np.int64)
    out_swap = np.empty((len(first), len(bin_starts)), dtype=np.bool_)
    _unordered_pair_representatives(
        np.ascontiguousarray(alt, dtype=np.float64), np.asarray(bin_starts, dtype=np.int64),
        np.asarray(bin_stops, dtype=np.int64), np.asarray(first, dtype=np.int64),
        np.asarray(second, dtype=np.int64), out_rep, out_swap,
    )
    return out_rep, out_swap


@kernel(overloads=((_F4, _F3, types.int64, types.int64, _F2),), cache=True, inline="always", nogil=True)
def own_count_ratios(class_lik, law, sample, site, out):
    """Normalize each own genotype-configuration count law against the site's class law."""
    own = law.shape[2]
    for config in range(4):
        mean = 0.0
        for c in range(own):
            mean += law[site, sample, c] * class_lik[sample, site, config, c]
        for c in range(own):
            out[config, c] = class_lik[sample, site, config, c] / mean if mean > 0.0 else 1.0


@kernel(overloads=((types.int64, types.int64, types.float64, types.float64, types.float64, types.float64,
                    types.float64, types.float64),), cache=True, inline="always", nogil=True)
def donor_ratio(config, allele, alt_count, depth, error, loss, expected, allele_misread=0.0):
    """GL-anchored count ratio for replacing an own base with an independent donor allele.

    The configuration indexes the recipient's observed alleles. The donor's physical allele passes through
    the same misread channel, followed by base error. Heterozygous configurations are donor-neutral.
    A carried named label bypasses this calculation and uses the own-law marginal."""
    if depth <= 0.0 or config == 1 or config == 2:
        return 1.0
    if allele_misread == 0.0 and allele == config // 2:
        return 1.0
    observed_alt = allele_misread + (1.0 - 2.0 * allele_misread) * allele
    donor = error + (1.0 - 2.0 * error) * observed_alt
    called = alt_count / depth
    return loss + (1.0 - loss) * (called * donor / expected + (1.0 - called) * (1.0 - donor) / (1.0 - expected))


@kernel(overloads=((types.float64, types.float64, types.boolean),), cache=True, inline="always", nogil=True)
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
