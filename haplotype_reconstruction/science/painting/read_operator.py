"""Site tables and compiled bin matrices of the painting read state."""

from __future__ import annotations

import math

import numpy as np
from numba import prange, types

from ...core.kernels import bounded_team, kernel
from ..shared.observation import miss_class_ratios
from .read_factor import (
    MATRIX_CHUNK_BINS,
    _untempered_ratios,
    configuration_weights,
    donor_ratio,
    own_count_ratios,
    pair_representatives,
    unordered_pair_representatives,
)

_F1 = types.float64[::1]
_F2 = types.float64[:, ::1]
_F3 = types.float64[:, :, ::1]
_F4 = types.float64[:, :, :, ::1]
_I1 = types.int64[::1]
_I2 = types.int64[:, ::1]
_B1 = types.boolean[::1]
_B2 = types.boolean[:, ::1]
_M5 = types.float32[:, :, :, :, ::1]
_I = types.int64
_B = types.boolean
_F = types.float64

# Bin bounds, unordered pairs, allele codes and probabilities, class operators and laws, bypassed rows and site factors.
TAPE = types.Tuple((_I1, _I1, _I1, _I1, _I2, _F2, _F4, _F3, _B1, _F4))
# Compact site factors: each allele of a site is coded 0 (REF), 1 (ALT), 2 (an uncalled named class's fill, one value
# per site) or 3 (BACKGROUND's law, the cohort ALT frequency); 16 ordered code pairs and one repeated uncalled named
# label (two copies of one uncalled founder share one physical allele). A constant number of rows whatever K.
ALLELE_FACTOR_ROWS = 17


def donor_arrival_weights(sites):
    """float64[1, sites, 1]: the foreign axis has one entry, an unlabelled foreign read, which every arrival takes
    (the same for every recipient)."""
    return np.ones((1, sites, 1))


@kernel(overloads=((_F4, _F3, _B2, _F2, _F3, _F2, _F, _I2, _I1, _I1, _F3, _F1, _F1, _B1, _F4, _F, _F1, _F),),
        cache=True, parallel=True, nogil=True)
def _site_factors(class_lik, law, seen, alt, gl, cohort, epsilon, codes, first, second, counts, error, loss,
                  bypass, out, allele_misread, miss, homozygote_factor):
    """Build the sites' GL ratios in parallel. ``gl`` are the likelihoods through the allele-loss channel (L_m) and
    ``miss`` [sites] the sites' signed rates: a missed cell's class factors are those of the surviving allele's
    homozygote (miss_class_ratios)."""
    samples, sites, rows, width = out.shape
    own = law.shape[2]
    named = len(alt) - 1
    for item in prange(samples * sites):
        s, t = item // sites, item % sites
        if not seen[s, t] or bypass[s]:
            out[s, t] = 1.0
            continue
        kappa = np.empty((4, width))
        own_count_ratios(class_lik, law, s, t, kappa)
        if width > own:
            ref, alt_count = counts[s, t]
            depth = ref + alt_count
            e = error[s]
            for config in range(4):
                expected = e if config == 0 else 1.0 - e if config == 3 else 0.5
                ratio_ref = donor_ratio(config, 0, alt_count, depth, e, loss[s], expected, allele_misread)
                ratio_alt = donor_ratio(config, 1, alt_count, depth, e, loss[s], expected, allele_misread)
                # A foreign read is unlabelled: its allele follows the cohort frequency (BACKGROUND, the last allele
                # row), and the ratio is linear in the donor's ALT probability.
                kappa[config, own] = alt[named, t] * ratio_alt + (1.0 - alt[named, t]) * ratio_ref
        g0, g1, g2 = gl[s, t]
        miss_class_ratios(kappa, g0, g1, g2, miss[t], homozygote_factor)
        background = cohort[s, t]
        fill = 0.5  # the site's uncalled named fill (code 2): one value per site (_make_tape)
        if codes.size:
            for k in range(named):
                if codes[t, k] == 2:
                    fill = alt[k, t]
                    break
        for row in range(rows):
            if codes.size:
                same = row == ALLELE_FACTOR_ROWS - 1
                if same:
                    p = q = fill
                else:
                    x, y = row // 4, row % 4
                    p = float(x) if x < 2 else (fill if x == 2 else alt[named, t])
                    q = float(y) if y < 2 else (fill if y == 2 else alt[named, t])
            else:
                x, y = first[row], second[row]
                p, q = alt[x, t], alt[y, t]
                same = x == y and x < named
            w00, w01, w10, w11 = configuration_weights(p, q, bool(same))
            _untempered_ratios(kappa, g0, g1, g2, background, epsilon, w00, w01, w10, w11, out[s, t, row], allele_misread)


# Maximum bin length cached in a thread-local per-bin tempered factor buffer inside _compile_bins
# (1024 * 17 * 6 * 8 ~= 835 KB/thread, eliminating the ~7.8 GB full-contig tempered tape copy).
_BIN_TEMPER_MAX_SITES = 1024


# Callers may pass a strided input row and scratch matrix (views into larger work arrays).
@kernel(overloads=((TAPE, _I, _I, _I, _F1, _F1, _F2, _B, _F1),
                   (TAPE, _I, _I, _I, types.float64[:], _F1, types.float64[:, :], _B, _F1)), cache=True, nogil=True)
def _walk(tape, s, p, b, v, out, work, backward, exponents):
    """Apply a bin's sites in row or column order, keeping exact support and a separate log scale."""
    starts, stops, first, second, codes, alt, transition, _, bypass, factors = tape
    width = len(v)
    if bypass[s]:
        out[:] = 0.0
        out[0] = v[0]
        return 0.0
    x, y = first[p], second[p]
    repeated_named = x == y and x < len(alt) - 1
    current, moved = work[0], work[1]
    current[:] = v
    lg = 0.0
    start, stop = starts[b], stops[b]
    for offset in range(stop - start):
        t = stop - 1 - offset if backward else start + offset
        exponent = exponents[b] if len(exponents) == len(starts) else exponents[t]
        table = np.int64(p)
        if codes.size:
            first_code = codes[t, x]
            table = 4 * first_code + codes[t, y]
            # A called allele has the same configuration law for independent and repeated draws.
            if repeated_named and first_code == 2:
                table = ALLELE_FACTOR_ROWS - 1
        factor = factors[s, t, table]
        weighted = work[2]
        for j in range(width):
            weighted[j] = factor[j] if exponent == 1.0 else factor[j] ** exponent
        if backward:
            for j in range(width):
                weighted[j] *= current[j]
            for i in range(width):
                value = 0.0
                for j in range(width):
                    value += transition[t, s, i, j] * weighted[j]
                moved[i] = value
        else:
            for j in range(width):
                value = 0.0
                for i in range(width):
                    value += current[i] * transition[t, s, i, j]
                moved[j] = value * weighted[j]
        top = 0.0
        for j in range(width):
            top = max(top, moved[j])
        if top == 0.0:
            out[:] = 0.0
            return lg
        # Keep broad headroom in both directions. The final step always contributes its gauge for cross-pair sums.
        if top < 1e-100 or top > 1e100 or offset + 1 == stop - start:
            lg += math.log(top)
            for j in range(width):
                moved[j] /= top
        current, moved = moved, current
    out[:] = current
    return lg


@kernel(overloads=((_M5, _I, _I, _I, _B, _I1, _F1, _F1, _F2, _B),),
        cache=True, inline="always", nogil=True)
def apply_bin(matrix, s, p, b, swap, perm, v, out, work, backward):
    """Apply one bin's read matrix (backward) or its transpose (forward) in track orientation: with ``swap`` the
    class axis is permuted by ``perm`` on the way in and out."""
    width = len(v)
    oriented, target = v, out
    if swap:
        oriented, target = work[3], work[2]
        for j in range(width):
            oriented[j] = v[perm[j]]
    block = matrix[s, p, b]
    if backward:
        for i in range(width):
            value = 0.0
            for j in range(width):
                value += block[i, j] * oriented[j]
            target[i] = value
    else:
        for i in range(width):
            target[i] = 0.0
        for j in range(width):
            for i in range(width):
                target[i] += block[j, i] * oriented[j]
    if swap:
        for i in range(width):
            out[i] = target[perm[i]]


@kernel(overloads=((TAPE, _I2, _B2, _I1, _F4, _F3),), cache=True, parallel=True, nogil=True)
def _untempered_rows(tape, representative, swapped, swap_perm, rows, logs):
    """Apply each untempered adjoint to one in parallel over sample and bin chunks for the D5P carry."""
    bypass = tape[8]
    samples, pairs, bins, width = rows.shape
    chunks = (bins + MATRIX_CHUNK_BINS - 1) // MATRIX_CHUNK_BINS
    exponents = np.ones(bins)
    for task in prange(samples * chunks):
        s, chunk = np.int64(task // chunks), np.int64(task % chunks)
        boundary = np.ones(width)
        work = np.empty((3, width))
        for b in range(chunk * MATRIX_CHUNK_BINS, min(bins, (chunk + 1) * MATRIX_CHUNK_BINS)):
            for p in range(pairs):
                if bypass[s]:
                    rows[s, p, b] = 0.0
                    rows[s, p, b, 0] = 1.0
                    logs[s, p, b] = 0.0
                    continue
                r = representative[p, b] if representative.size else p
                if r == p:
                    logs[s, p, b] = _walk(tape, s, p, b, boundary, rows[s, p, b], work, np.bool_(True), exponents)
                else:
                    if swapped[p, b]:
                        for c in range(width):
                            rows[s, p, b, c] = rows[s, r, b, swap_perm[c]]
                    else:
                        rows[s, p, b] = rows[s, r, b]
                    logs[s, p, b] = logs[s, r, b]


@kernel(overloads=((_M5, _F2, _F2, _F4, _F3, _F3),), cache=True, parallel=True, nogil=True)
def carry_correction(matrix, weight, initial, rows, logs, scale):
    """D5P's second pass, using the same bin action as the painting recurrences."""
    samples, pairs, bins, width = rows.shape
    perm = np.arange(width)
    for task in prange(samples * pairs):
        s, p = np.int64(task // pairs), np.int64(task % pairs)
        law = initial[s].copy()
        moved = np.empty(width)
        work = np.empty((4, width))
        for b in range(bins):
            apply_bin(matrix, s, p, b, False, perm, law, moved, work, False)
            tempered, untempered = 0.0, 0.0
            for c in range(width):
                tempered += moved[c]
                untempered += law[c] * rows[s, p, b, c]
            if tempered > 0.0 and untempered > 0.0:
                delta = weight[s, b] * (math.log(untempered) + logs[s, p, b]) - math.log(tempered)
                scale[s, p, b] = delta
            if tempered > 0.0:
                for c in range(width):
                    law[c] = moved[c] / tempered


@kernel(overloads=((TAPE, _F2, _I2, _B2, _I1, _M5, _F3),),
        cache=True, parallel=True, nogil=True)
def _compile_bins(tape, exponent, representative, swapped, swap_perm, matrices, scales):
    """Multiply the basis rows together, tempering on the fly per bin and sharing canonical {g1, g2} pairs."""
    starts, stops, first, second, codes, alt, transition, _, bypass, factors = tape
    samples, pairs, bins, width, _ = matrices.shape
    chunks = (bins + MATRIX_CHUNK_BINS - 1) // MATRIX_CHUNK_BINS
    per_bin_exp = exponent.shape[1] == bins
    for task in prange(samples * chunks):
        s, chunk = task // chunks, task % chunks
        b_start = chunk * MATRIX_CHUNK_BINS
        b_stop = min(bins, (chunk + 1) * MATRIX_CHUNK_BINS)
        max_len = 0
        if codes.size and not bypass[s]:
            for b in range(b_start, b_stop):
                blen = stops[b] - starts[b]
                if blen <= _BIN_TEMPER_MAX_SITES and blen > max_len:
                    max_len = blen
        bin_factors = np.empty((max_len, ALLELE_FACTOR_ROWS, width)) if max_len > 0 else np.empty((0, 0, 0))
        current = np.empty((width, width))
        moved = np.empty_like(current)
        weighted = np.empty(width)
        row_max = np.empty(width)
        row_gauge = np.empty(width)
        for b in range(b_start, b_stop):
            b0 = starts[b]
            b1 = stops[b]
            blen = b1 - b0
            use_cache = False
            if max_len > 0 and 0 < blen <= _BIN_TEMPER_MAX_SITES and not bypass[s]:
                need_pow = False
                if per_bin_exp:
                    w_bin = exponent[s, b]
                    need_pow = w_bin != 1.0
                else:
                    w_bin = 1.0
                    for t in range(b0, b1):
                        if exponent[s, t] != 1.0:
                            need_pow = True
                            break
                if need_pow:
                    for offset in range(blen):
                        t = b0 + offset
                        w = w_bin if per_bin_exp else exponent[s, t]
                        if w == 1.0:
                            for row in range(ALLELE_FACTOR_ROWS):
                                for c in range(width):
                                    bin_factors[offset, row, c] = factors[s, t, row, c]
                        else:
                            for row in range(ALLELE_FACTOR_ROWS):
                                for c in range(width):
                                    bin_factors[offset, row, c] = factors[s, t, row, c] ** w
                    use_cache = True
            for p in range(pairs):
                if bypass[s]:
                    matrices[s, p, b] = 0.0
                    matrices[s, p, b, 0, 0] = 1.0
                    scales[s, p, b] = 0.0
                    continue
                r = representative[p, b] if representative.size else p
                if r != p:
                    if swapped[p, b]:
                        for i in range(width):
                            pi = swap_perm[i]
                            for j in range(width):
                                matrices[s, p, b, i, j] = matrices[s, r, b, pi, swap_perm[j]]
                    else:
                        matrices[s, p, b] = matrices[s, r, b]
                    scales[s, p, b] = scales[s, r, b]
                    continue
                x, y = first[p], second[p]
                repeated = x == y and x < len(alt) - 1
                current[:, :] = 0.0
                for c in range(width):
                    current[c, c] = 1.0
                row_gauge[:] = 0.0
                for t in range(b0, b1):
                    table = p
                    if codes.size:
                        code = codes[t, x]
                        table = ALLELE_FACTOR_ROWS - 1 if repeated and code == 2 else 4 * code + codes[t, y]
                    if use_cache:
                        offset = t - b0
                        for j in range(width):
                            weighted[j] = bin_factors[offset, table, j]
                    else:
                        power = exponent[s, b if per_bin_exp else t]
                        factor = factors[s, t, table]
                        for j in range(width):
                            weighted[j] = factor[j] if power == 1.0 else factor[j] ** power
                    row_max[:] = 0.0
                    for j in range(width):
                        moved[j] = 0.0
                        for i in range(width):
                            coefficient = transition[t, s, i, j]
                            for r_idx in range(width):
                                moved[j, r_idx] += current[i, r_idx] * coefficient
                        for r_idx in range(width):
                            value = moved[j, r_idx]
                            value *= weighted[j]
                            moved[j, r_idx] = value
                            row_max[r_idx] = max(row_max[r_idx], value)
                    current, moved = moved, current
                    # Each basis row is a separate input. Its gauge can be carried without
                    # allowing another input row's mass to underflow it.
                    for i in range(width):
                        top = row_max[i]
                        if top == 0.0:
                            row_gauge[i] = -np.inf
                        elif top < 1e-100 or top > 1e100 or t + 1 == b1:
                            row_gauge[i] += math.log(top)
                            for j in range(width):
                                current[j, i] /= top
                gauge = np.max(row_gauge)
                if not math.isfinite(gauge):
                    gauge = 0.0
                for i in range(width):
                    scale = math.exp(row_gauge[i] - gauge)
                    for j in range(width):
                        matrices[s, p, b, i, j] = current[j, i] * scale
                scales[s, p, b] = gauge


@kernel(overloads=((_F4, _F3, _F2, _F1, _F4, _F3),), cache=True, parallel=True, nogil=True)
def _foreign_chain(transition, law, survival, depth, chain, chain_law):
    sites, samples, own, _ = transition.shape
    for t in prange(sites):
        for s in range(samples):
            m = depth[s]
            phi = survival[s, t]
            p0 = math.exp(-m)
            p1 = -math.expm1(-m)
            q = math.exp(-m * (1.0 - phi))
            p01 = -math.expm1(-m * (1.0 - phi))
            leave = p0 * (p01 / p1) if m > 0.0 else 1.0 - phi
            for i in range(own):
                for j in range(own):
                    chain[t, s, i, j] = q * transition[t, s, i, j]
                chain[t, s, i, own] = p01
            for j in range(own):
                chain[t, s, own, j] = leave * law[t, s, j]
                chain_law[t, s, j] = p0 * law[t, s, j]
            chain[t, s, own, own] = 1.0 - leave
            chain_law[t, s, own] = p1


def foreign_chain(transition, law, survival, depth):
    """The read chain with the foreign class as its last class: (float64[L, n, C + 1, C + 1] class operators from the
    previous selected site, float64[L, n, C + 1] class laws).

    A foreign read is unlabelled and the foreign class represents Poisson occupancy (at least one foreign read at the
    site). With m the Poisson mean foreign depth, phi the library's read survival over the gap, p0 = exp(-m),
    p1 = 1 - exp(-m), q = exp(-m (1 - phi)) the probability that no foreign read arrives and p01 = 1 - q: an own
    class stays own with q (moving by its own operator T) and enters the foreign class with p01; the foreign class
    exits to the own class law with leave = p0 * p01 / p1 (limit 1 - phi as m -> 0) and remains foreign with
    1 - leave. This is the exact reversible Poisson-occupancy transition for the stationary class law
    (p0 * law, p1). A sample without foreign depth (m = 0) never enters the class."""
    transition = np.ascontiguousarray(transition, dtype=np.float64)
    width = transition.shape[2] + 1
    chain = np.empty((*transition.shape[:2], width, width))
    chain_law = np.empty((*transition.shape[:2], width))
    _foreign_chain(transition, np.ascontiguousarray(law, dtype=np.float64),
                   np.ascontiguousarray(survival, dtype=np.float64), np.ascontiguousarray(depth, dtype=np.float64),
                   chain, chain_law)
    return chain, chain_law


def site_tape(parts, observed, alt, gl, cohort, epsilon, starts, stops, counts, error, loss, depth, bypass,
              allele_misread=0.0, chain=None, miss=None, homozygote_factor=0.0):
    """Build reusable site tables and the entry law: (tape, float64[n, C]). ``chain``: the class operators and laws
    with the foreign class (foreign_chain) of a builder with a foreign share; the chain then has one class more than
    ``parts``, whose site factor is the foreign read's count ratio. ``miss``: the sites' allele-loss rates (None: 0), with
    ``gl`` already through the channel (science.shared.observation)."""
    return _make_tape(parts, observed, alt, gl, cohort, epsilon, starts, stops, counts, error, loss, depth, bypass,
                      allele_misread, chain, miss, homozygote_factor)


def _compact_codes(alt: np.ndarray) -> np.ndarray:
    """int64[sites, S] compact allele codes (ALLELE_FACTOR_ROWS): named alleles 0 / 1 / 2 (fractional), BACKGROUND's
    0 / 1 / 3; or an empty array, meaning one factor row per label pair, when some site's fractional named alleles do
    not share one value. The panel fills every uncalled named allele of a site with the same frequency, so production
    tapes are compact; BACKGROUND's own law (the cohort's) is the fourth code."""
    alt = np.ascontiguousarray(alt, dtype=np.float64)
    codes = np.empty((alt.shape[1], alt.shape[0]), dtype=np.int64)
    mismatched = np.empty(alt.shape[1], dtype=np.bool_)
    with bounded_team(-(-alt.shape[1] // CODE_BLOCK_SITES)):
        _code_sites(alt, codes, mismatched)
    if len(alt) > 1 and mismatched.any():
        return np.empty((0, 0), dtype=np.int64)
    return codes


# Sites per work item of the parallel allele coding (dimension-only scheduling: no effect on any value).
CODE_BLOCK_SITES = 4096


@kernel(overloads=((_F2, _I2, _B1), (types.Array(types.float64, 2, "C", readonly=True), _I2, _B1)),
        cache=True, parallel=True, nogil=True)
def _code_sites(alt, codes, mismatched):
    """_compact_codes per site in parallel over site blocks: codes[t] the site's allele codes, mismatched[t] whether
    a fractional named allele differs from the site's first fractional named allele (NaN never equals it)."""
    labels, sites = alt.shape
    named = labels - 1
    for block in prange((sites + CODE_BLOCK_SITES - 1) // CODE_BLOCK_SITES):
        for t in range(block * CODE_BLOCK_SITES, min(sites, (block + 1) * CODE_BLOCK_SITES)):
            reference = 0.0
            found = False
            bad = False
            for k in range(labels):
                value = alt[k, t]
                if value == 0.0:
                    codes[t, k] = 0
                elif value == 1.0:
                    codes[t, k] = 1
                elif k == named:
                    codes[t, k] = 3
                else:
                    codes[t, k] = 2
                    if not found:
                        reference = value
                        found = True
                    if value != reference:
                        bad = True
            mismatched[t] = bad


def _make_tape(parts, observed, alt, gl, cohort, epsilon, starts, stops, counts, error, loss, depth, bypass,
               allele_misread=0.0, chain=None, miss=None, homozygote_factor=0.0):
    transition, law, class_lik = parts
    alt = np.ascontiguousarray(alt, dtype=np.float64)
    first, second = np.triu_indices(len(alt))
    codes = _compact_codes(alt)
    # the tape keeps neither array and its kernels only read them: a copy only where layout, type or writability differ
    observed = np.require(observed, requirements=("C", "W"))
    gl = np.require(gl, dtype=np.float64, requirements=("C", "W"))
    foreign = chain is not None
    width = law.shape[2] + (1 if foreign else 0)
    raw = np.empty((len(observed), observed.shape[1], ALLELE_FACTOR_ROWS if codes.size else len(first), width))
    miss = np.zeros(observed.shape[1]) if miss is None else np.ascontiguousarray(miss, dtype=np.float64)
    _site_factors(class_lik, law, observed, alt, gl, np.ascontiguousarray(cohort), float(epsilon), codes, first,
                  second, counts, error, loss, bypass, raw, float(allele_misread), miss, float(homozygote_factor))
    entry = max(0, int(starts[0]) - 1)
    own_law = law[entry].copy()
    if foreign:
        # A sample with no foreign depth (QC A's corrected rows, ReadEmissionBuilder.foreign_depth) never enters its
        # foreign classes: no entry mass, no arrival. Their factor is then free, and a unit or GL-anchored one at its
        # observed sites let their backward messages, which meet no forward mass, set the max-normalisations and the
        # bin products' shared gauge over the own classes (own maxima down to 2.6e-22 on 30 kb reads, 4.23 qca
        # review). Zero leaves them only the own classes' restart. Exact: their forward mass is zero either way.
        unreachable = (depth == 0.0) & ~np.asarray(bypass, dtype=bool)
        if unreachable.any():
            raw[..., law.shape[2]:][unreachable[:, None] & observed] = 0.0
        transition, law = chain
        initial = law[entry].copy()
    else:
        initial = own_law
    initial[bypass] = 0.0
    initial[bypass, 0] = 1.0
    starts, stops = np.array(starts, dtype=np.int64), np.array(stops, dtype=np.int64)
    tape = (starts, stops, first, second, codes, alt, transition, law, bypass, raw)
    return tape, initial


def _representatives(tape, *, unordered: bool = False, shared=None):
    key = ("rep_unordered" if unordered else "rep_ordered")
    if shared is not None and key in shared:
        return shared[key]
    starts, stops, first, second, _, alt = tape[:6]
    if unordered:
        result = unordered_pair_representatives(alt, starts, stops, first, second)
    else:
        rep = pair_representatives(alt, starts, stops, first, second)
        result = rep, np.zeros(rep.shape, dtype=np.bool_)
    if shared is not None:
        shared[key] = result
    return result


def _correction_rows(tape, initial, representative, swapped, swap_perm, shared):
    """Untempered D5P rows depend only on the common tape."""
    if shared is not None and "rows" in shared:
        return shared["rows"]
    shape = (len(initial), len(tape[2]), len(tape[0]))
    rows = np.empty((*shape, initial.shape[1]))
    logs = np.empty(shape)
    _untempered_rows(tape, representative, swapped, swap_perm, rows, logs)
    if shared is not None:
        shared["rows"] = rows, logs
    return rows, logs


def bin_matrices(tape, initial, weight, bins=None, *, shared=None, swap_perm=None):
    """(float32[n, U, B, C, C] read matrices, float64[n, U, B] log scales with the tempering correction) of the
    site tape at the tempering weights ``weight``, compiled once for repeated chain fits and decodes.

    When ``swap_perm`` (int64[C], the homologue-swap permutation of a homologue-symmetric read chain) is supplied,
    canonicalizes unordered allele-group pairs {g1, g2} to cut C^3 chain work up to 2x and permutes mirrored pairs
    by ``swap_perm``. Tempering runs on the fly per bin inside ``_compile_bins`` without copying the full site tape.
    """
    weight = np.require(weight, dtype=np.float64, requirements=("C", "W"))
    initial = np.require(initial, dtype=np.float64, requirements=("C", "W"))
    width = initial.shape[1]
    unordered = swap_perm is not None
    if swap_perm is None:
        perm = np.arange(width, dtype=np.int64)
    else:
        raw_perm = np.asarray(swap_perm)
        if raw_perm.dtype == np.bool_ or not (raw_perm.size == 0 or np.issubdtype(raw_perm.dtype, np.integer)):
            raise ValueError(f"swap_perm must have an integer dtype, got {raw_perm.dtype}")
        if raw_perm.shape != (width,) or not bool(np.all((raw_perm >= 0) & (raw_perm < width))):
            raise ValueError(f"swap_perm must have shape ({width},) with indices in [0, {width}), got shape {raw_perm.shape}")
        perm = np.require(raw_perm, dtype=np.int64, requirements=("C", "W"))
        if not np.array_equal(perm[perm], np.arange(width, dtype=np.int64)):
            raise ValueError("swap_perm must be an involution (swap_perm[swap_perm] == arange(width))")
    representative, swapped = _representatives(tape, unordered=unordered, shared=shared)
    shape = (len(initial), len(tape[2]), len(tape[0]))
    matrices = np.empty((*shape, width, width), dtype=np.float32)
    scale = np.empty(shape)
    _compile_bins(tape, weight, representative, swapped, perm, matrices, scale)
    if np.any(weight != 1.0):
        rows, logs = _correction_rows(tape, initial, representative, swapped, perm, shared)
        carry_correction(matrices, weight, initial, rows, logs, scale)
    if bins is not None:
        matrices = np.ascontiguousarray(matrices[:, :, bins])
        scale = np.ascontiguousarray(scale[:, :, bins])
    return matrices, scale
