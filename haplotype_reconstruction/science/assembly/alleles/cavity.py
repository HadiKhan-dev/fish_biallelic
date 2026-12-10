"""Ordered-pair bin cavity HMM shared by assembly gap refit and selection context refit.

Owns the bin-level log-emission grid (called founder alleles 0/1, panel-mean uncalled alleles code 2,
and cohort-law background copies code 3), the redraw forward-backward cavity pass, incremental
dirty-block emission updates, and streaming cavity-weighted emission-gain reductions.
All arithmetic is strictly 0/1 (REF/ALT) swap symmetric and O(N * B * (K + 1)^2) in time and memory.
Must not assemble, schedule workers, read storage or inspect process state.
Method: docs/methods/selection.md#ls27 and docs/methods/assembly.md.
"""

from __future__ import annotations

import numpy as np
from numba import get_num_threads, prange, types

from ....core.kernels import kernel
from .parameters import TINY_LIKELIHOOD

__all__ = [
    "_emission_grid",
    "_emission_grid_with_code2",
    "_emission_grid_blocks",
    "_copy_blocks",
    "_redraw_forward",
    "_redraw_backward",
    "_carrier_weights_lanes",
    "_carrier_weights",
    "_cavity_block_stats",
    "block_recombination_probability",
    "cavity_workspace_bytes",
]

# Numerical floor for zero-span blocks and exact Haldane recombination ceiling (1/2) for the
# within-block recombination mixture log Bayes factor inside _cavity_block_stats.
_MIN_BLOCK_RECOMB = 1e-6
_MAX_BLOCK_RECOMB = 0.5

# Per site, a copy state's allele probability is 0 or 1 (a called founder), the site's panel-call frequency (an
# uncalled founder) or the cell's cohort ALT frequency (the background state, a copy no founder explains: the
# unexplained copy's law, science.shared.misfit): codes 0, 1, 2, 3. The emission term of a state pair depends only
# on its unordered code pair, terms 0-9 for (0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (2, 2), (2, 3),
# (3, 3), or, for a founder paired with itself (both copies one founder), on its code: terms 10, 11, 12. Two
# background copies, term 9, draw the cohort genotype itself.
_EMISSION_TERMS = 13
_TERM_LOW = (0, 0, 0, 0, 1, 1, 1, 2, 2, 3)
_TERM_HIGH = (0, 1, 2, 3, 1, 2, 3, 2, 3, 3)
_CODE_PAIR_TERM = (0, 1, 2, 3, 1, 4, 5, 6, 2, 5, 7, 8, 3, 6, 8, 9)
_SELF_TERM = 10
_SELF_UNCALLED_TERM = 12
_BACKGROUND_PAIR_TERM = 9


@kernel(overloads=((types.int64, types.float64, types.float64),), cache=True, inline="always", nogil=True)
def _code_probability(code, uncalled, unexplained):
    return unexplained if code == 3 else (uncalled if code == 2 else float(code))


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 1, "C", readonly=True),
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    inline="always",
    nogil=True,
)
def _fill_site_terms(e, q0, q2, uncalled, tiny, out):
    """Fill the 13 log-emission terms for one observed informative cell (strictly REF/ALT symmetric)."""
    total = (e[0] + e[2]) + e[1]
    q1 = 1.0 - (q0 + q2)
    if q1 < 0.0:
        q1 = 0.0
    unexplained = q2 + 0.5 * q1
    for term in range(_EMISSION_TERMS):
        if term == _BACKGROUND_PAIR_TERM:
            p0 = q0
            p1 = q1
            p2 = q2
        elif term < _SELF_TERM:
            qi = _code_probability(_TERM_LOW[term], uncalled, unexplained)
            qj = _code_probability(_TERM_HIGH[term], uncalled, unexplained)
            p0 = (1.0 - qi) * (1.0 - qj)
            p2 = qi * qj
            p1 = 1.0 - (p0 + p2)
        else:
            qi = _code_probability(term - _SELF_TERM, uncalled, unexplained)
            p0 = 1.0 - qi
            p1 = 0.0
            p2 = qi
        likelihood = ((e[0] * p0 + e[2] * p2) + e[1] * p1) / total if total > 0.0 else 1.0 / 3.0
        if likelihood < tiny:
            likelihood = tiny
        out[term] = np.log(likelihood)


@kernel(
    overloads=tuple(
        (
            types.Array(types.int8, 2, "C", readonly=frozen),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=frozen),
            types.Array(types.int64, 1, "C", readonly=frozen),
        )
        for frozen in (False, True)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _emission_grid(h, gl, observed, cohort, starts, stops):
    """Per sample and bin, the summed log emission of every copy-state pair (sites added in
    ascending order); the per-site ALT frequency of an uncalled founder allele, (1 + called ALT) / (2 + called).
    ``gl`` are the component's mixed likelihoods (the run's outlier rate against the cohort law,
    science.shared.observation), so a copy-state pair's site term is log[(1 - eps) P + eps B] up to the cell's own
    constant (the row's sum). ``cohort`` float64[N, L, 2]: the cells' cohort homozygote shares (q0, q2), the law of
    the background state: one background copy is ALT with q2 + q1 / 2, two draw the genotype (q0, q1, q2)."""
    n, length, _ = gl.shape
    k = len(h)
    s = k + 1
    emission = np.zeros((n, len(starts), s, s))
    background = np.empty(length)
    informative = np.empty(length, dtype=np.bool_)
    code = np.empty((s, length), dtype=np.int64)
    for site in range(length):
        called = 0
        alt = 0
        for i in range(k):
            if h[i, site] >= 0:
                called += 1
                alt += h[i, site]
                code[i, site] = h[i, site]
            else:
                code[i, site] = 2
        code[k, site] = 3
        background[site] = (1.0 + alt) / (2.0 + called)
        informative[site] = called > 0
    width = 0
    for b in range(len(starts)):
        width = max(width, stops[b] - starts[b])
    pair_term = np.array(_CODE_PAIR_TERM)
    tiny = TINY_LIKELIHOOD
    for sample in prange(n):
        terms = np.empty((width, _EMISSION_TERMS))
        for b in range(len(starts)):
            start, stop = starts[b], stops[b]
            for site in range(start, stop):
                if not observed[sample, site] or not informative[site]:
                    continue
                _fill_site_terms(
                    gl[sample, site],
                    cohort[sample, site, 0],
                    cohort[sample, site, 1],
                    background[site],
                    tiny,
                    terms[site - start],
                )
            for i in range(s):
                for j in range(i, s):
                    value = 0.0
                    for site in range(start, stop):
                        if not observed[sample, site] or not informative[site]:
                            continue
                        if i == j and i < k:
                            term = _SELF_TERM + code[i, site]
                        else:
                            term = pair_term[4 * code[i, site] + code[j, site]]
                        value += terms[site - start, term]
                    emission[sample, b, i, j] = value
                    emission[sample, b, j, i] = value
    return emission, background


@kernel(
    overloads=tuple(
        (
            types.Array(types.int8, 2, "C", readonly=frozen),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=frozen),
            types.Array(types.int64, 1, "C", readonly=frozen),
        )
        for frozen in (False, True)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _emission_grid_with_code2(h, gl, observed, cohort, starts, stops):
    """Single-pass baseline emission grid plus exact code=2 (panel-mean uncalled) emissions.

    Returns:
      - em_full    float64[N, B, K+1, K+1]: exact summed log emissions of h + background (state K)
      - em_unc     float64[N, B, K+1]:      exact code=2 emission paired with state j in 0..K
      - em_self_c2 float64[N, B]:           exact code=2 self-homozygous emission (term 12)

    Using code=2 (panel mean) avoids any background-magnet bias when evaluating Delta_own of a
    founder row against masking it to uncalled (-1). O(N * L + N * B * (K+1)^2), one 4D allocation.
    """
    n, length, _ = gl.shape
    k = len(h)
    s = k + 1
    bins = len(starts)
    emission = np.zeros((n, bins, s, s))
    em_unc = np.zeros((n, bins, s))
    em_self_c2 = np.zeros((n, bins))
    background = np.empty(length)
    informative = np.empty(length, dtype=np.bool_)
    code = np.empty((s, length), dtype=np.int64)
    for site in range(length):
        called = 0
        alt = 0
        for i in range(k):
            if h[i, site] >= 0:
                called += 1
                alt += h[i, site]
                code[i, site] = h[i, site]
            else:
                code[i, site] = 2
        code[k, site] = 3
        background[site] = (1.0 + alt) / (2.0 + called)
        informative[site] = called > 0
    width = 0
    for b in range(bins):
        width = max(width, stops[b] - starts[b])
    pair_term = np.array(_CODE_PAIR_TERM)
    tiny = TINY_LIKELIHOOD
    for sample in prange(n):
        terms = np.empty((width, _EMISSION_TERMS))
        for b in range(bins):
            start, stop = starts[b], stops[b]
            self_val = 0.0
            for site in range(start, stop):
                if not observed[sample, site] or not informative[site]:
                    continue
                _fill_site_terms(
                    gl[sample, site],
                    cohort[sample, site, 0],
                    cohort[sample, site, 1],
                    background[site],
                    tiny,
                    terms[site - start],
                )
                self_val += terms[site - start, _SELF_UNCALLED_TERM]
            em_self_c2[sample, b] = self_val
            for j in range(s):
                uval = 0.0
                for site in range(start, stop):
                    if not observed[sample, site] or not informative[site]:
                        continue
                    uval += terms[site - start, pair_term[8 + code[j, site]]]
                em_unc[sample, b, j] = uval
            for i in range(s):
                for j in range(i, s):
                    value = 0.0
                    for site in range(start, stop):
                        if not observed[sample, site] or not informative[site]:
                            continue
                        if i == j and i < k:
                            term = _SELF_TERM + code[i, site]
                        else:
                            term = pair_term[4 * code[i, site] + code[j, site]]
                        value += terms[site - start, term]
                    emission[sample, b, i, j] = value
                    emission[sample, b, j, i] = value
    return emission, em_unc, em_self_c2


@kernel(
    overloads=tuple(
        (
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=frozen),
            types.Array(types.int64, 1, "C", readonly=frozen),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
        )
        for frozen in (False, True)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _emission_grid_blocks(h, gl, observed, cohort, starts, stops, blocks, emission):
    """Overwrite ``emission[:, b]`` for each bin ``b`` in ``blocks`` using masked alleles ``h``."""
    n = gl.shape[0]
    k = len(h)
    s = k + 1
    m = len(blocks)
    if m == 0:
        return
    width = 0
    for idx in range(m):
        b = blocks[idx]
        width = max(width, stops[b] - starts[b])
    background = np.empty((m, width))
    informative = np.empty((m, width), dtype=np.bool_)
    code = np.empty((m, s, width), dtype=np.int8)
    for idx in range(m):
        b = blocks[idx]
        start, stop = starts[b], stops[b]
        for site in range(start, stop):
            off = site - start
            called = 0
            alt = 0
            for i in range(k):
                if h[i, site] >= 0:
                    called += 1
                    alt += h[i, site]
                    code[idx, i, off] = h[i, site]
                else:
                    code[idx, i, off] = 2
            code[idx, k, off] = 3
            background[idx, off] = (1.0 + alt) / (2.0 + called)
            informative[idx, off] = called > 0
    pair_term = np.array(_CODE_PAIR_TERM)
    tiny = TINY_LIKELIHOOD
    for sample in prange(n):
        terms = np.empty((width, _EMISSION_TERMS))
        for idx in range(m):
            b = blocks[idx]
            start, stop = starts[b], stops[b]
            length_b = stop - start
            for off in range(length_b):
                site = start + off
                if not observed[sample, site] or not informative[idx, off]:
                    continue
                _fill_site_terms(
                    gl[sample, site],
                    cohort[sample, site, 0],
                    cohort[sample, site, 1],
                    background[idx, off],
                    tiny,
                    terms[off],
                )
            for i in range(s):
                for j in range(i, s):
                    value = 0.0
                    for off in range(length_b):
                        site = start + off
                        if not observed[sample, site] or not informative[idx, off]:
                            continue
                        if i == j and i < k:
                            term = _SELF_TERM + code[idx, i, off]
                        else:
                            term = pair_term[4 * code[idx, i, off] + code[idx, j, off]]
                        value += terms[off, term]
                    emission[sample, b, i, j] = value
                    emission[sample, b, j, i] = value


@kernel(
    overloads=(
        (
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _copy_blocks(src, dst, blocks):
    """Copy ``src[:, b]`` into ``dst[:, b]`` for ``b`` in ``blocks`` without allocating a temporary."""
    n, _, s, _ = src.shape
    m = len(blocks)
    for sample in prange(n):
        for idx in range(m):
            b = blocks[idx]
            for i in range(s):
                for j in range(s):
                    dst[sample, b, i, j] = src[sample, b, i, j]


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _redraw_forward(x, pi, r):
    s = len(pi)
    out = np.empty_like(x)
    row = x.sum(axis=1)
    col = x.sum(axis=0)
    total = x.sum()
    for i in range(s):
        for j in range(s):
            out[i, j] = (
                (1 - r) ** 2 * x[i, j] + r * (1 - r) * (row[i] * pi[j] + pi[i] * col[j]) + r * r * pi[i] * pi[j] * total
            )
    return out


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _redraw_backward(x, pi, r):
    s = len(pi)
    out = np.empty_like(x)
    row = x @ pi
    col = pi @ x
    total = pi @ row
    for i in range(s):
        for j in range(s):
            out[i, j] = (1 - r) ** 2 * x[i, j] + r * (1 - r) * (row[i] + col[j]) + r * r * total
    return out


@kernel(
    overloads=tuple(
        (
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=frozen),
            types.float64,
            types.float64,
            types.float64,
            types.int64,
        )
        for frozen in (False, True)
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _carrier_weights_lanes(weights, intervals_morgans, rate, background_mass, count_band, lanes):
    """Per sample and bin, the normalised cavity weights (bin emission excluded) of the ordered
    state pairs (forward-backward over bins, each step normalised), written over ``weights``,
    which holds the summed log emissions on entry (a sample's are read before its cavity weights
    replace them, so one (N, B, S, S) array serves both). Returns per sample and bin the MAP
    number of background copies (0, 1, 2): the smallest count among state pairs whose posterior
    weight is within ``count_band`` times the largest weight (the conservative side)."""
    n, bins, s, _ = weights.shape
    pi = np.full(s, (1 - background_mass) / (s - 1))
    pi[-1] = background_mass
    slots = np.empty((n, bins), dtype=np.int8)
    active = min(n, max(1, lanes))
    for lane in prange(active):
        predicted = np.empty((bins, s, s))
        e_b = np.empty((s, s))
        for sample in range(lane, n, active):
            x = np.outer(pi, pi)
            for b in range(bins):
                if b:
                    x = _redraw_forward(x, pi, -np.expm1(-(rate * intervals_morgans[b - 1])))
                predicted[b] = x
                e_b[:, :] = np.exp(weights[sample, b] - np.max(weights[sample, b]))
                weights[sample, b] = e_b
                x = x * e_b
                x /= x.sum()
            beta = np.ones((s, s))
            for b in range(bins - 1, -1, -1):
                e_b[:, :] = weights[sample, b]
                w = predicted[b] * beta
                w /= w.sum()
                weights[sample, b] = w
                w = w * e_b
                w /= w.sum()
                best = w[0, 0]
                for i in range(s):
                    for j in range(s):
                        if w[i, j] > best:
                            best = w[i, j]
                floor = best - count_band * best
                count = 2
                for i in range(s):
                    for j in range(s):
                        if w[i, j] >= floor:
                            value = (1 if i == s - 1 else 0) + (1 if j == s - 1 else 0)
                            if value < count:
                                count = value
                slots[sample, b] = count
                if b:
                    beta = _redraw_backward(beta * e_b, pi, -np.expm1(-(rate * intervals_morgans[b - 1])))
                    beta /= beta.sum()
    return slots


def _carrier_weights(weights, intervals_morgans, rate, background_mass, count_band):
    lanes = min(int(weights.shape[0]), max(1, int(get_num_threads())))
    return _carrier_weights_lanes(weights, intervals_morgans, rate, background_mass, count_band, lanes)


def block_recombination_probability(intervals_morgans: np.ndarray, rate: float, bins: int) -> np.ndarray:
    """float64[bins]: per-bin within-block recombination probability from the HMM genetic map.

    Each bin's genetic span is the mean of its flanking center-to-center intervals (or the sole
    adjacent interval at chromosome ends), mapped through ``1 - exp(-rate * span)`` and bounded
    between ``_MIN_BLOCK_RECOMB`` (log-floor at zero span) and ``_MAX_BLOCK_RECOMB`` (Haldane 1/2).
    """
    count = int(bins)
    span = np.zeros(count, dtype=np.float64)
    if count >= 2 and len(intervals_morgans) >= count - 1:
        iv = np.maximum(np.asarray(intervals_morgans[: count - 1], dtype=np.float64), 0.0)
        span[0] = iv[0]
        span[-1] = iv[-1]
        if count > 2:
            span[1:-1] = 0.5 * (iv[:-1] + iv[1:])
    r = max(0.0, float(rate))
    rho = -np.expm1(-(r * span))
    return np.ascontiguousarray(np.clip(rho, _MIN_BLOCK_RECOMB, _MAX_BLOCK_RECOMB), dtype=np.float64)


@kernel(
    overloads=((types.float64, types.float64, types.float64),),
    cache=True,
    inline="always",
    nogil=True,
)
def _mix_log_bf(delta, log_stay, log_switch):
    """Exact log((1 - rho) * exp(delta) + rho) without overflow/underflow; 0 at delta == 0."""
    a = delta + log_stay
    m = a if a >= log_switch else log_switch
    diff = a - log_switch
    if diff < 0.0:
        diff = -diff
    return m + np.log1p(np.exp(-diff))


@kernel(
    overloads=(
        (
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _cavity_block_stats(cavity, em_full, em_unc, em_self_c2, block_recomb):
    """Stream per-(founder, bin) expected carrier mass, raw delta_own, and recombinant-aware delta_mix.

    For each founder r in 0..K-1 and bin b in 0..B-1 with within-block recombination probability rho_b:
      - car_mass[r, b]  = sum_n [ cav[n, b, r, r] + sum_{j != r} (cav[n, b, r, j] + cav[n, b, j, r]) ]
      - delta_own[r, b] = sum_n [ cav[n, b, r, r] * d_rr + sum_{j != r} (cav[n, b, r, j] + cav[n, b, j, r]) * d_rj ]
      - delta_mix[r, b] = sum_n [ cav[n, b, r, r] * g(d_rr; rho_b)
                                + sum_{j != r} (cav[n, b, r, j] + cav[n, b, j, r]) * g(d_rj; rho_b) ]
    where g(d; rho) = log((1 - rho) * exp(d) + rho) bounds a within-block recombinant carrier's negative
    contribution at log(rho_b) so wide blocks with intact matching carriers never falsely unmask.
    Samples accumulate in ascending order per bin, so results are thread-count invariant.
    """
    n, bins, s, _ = cavity.shape
    k = s - 1
    car_mass = np.zeros((k, bins))
    delta_own = np.zeros((k, bins))
    delta_mix = np.zeros((k, bins))
    for b in prange(bins):
        rho = block_recomb[b]
        log_stay = np.log1p(-rho)
        log_switch = np.log(rho)
        for r in range(k):
            mass = 0.0
            delta = 0.0
            mix = 0.0
            for sample in range(n):
                w_rr = cavity[sample, b, r, r]
                if w_rr > 0.0:
                    d_rr = em_full[sample, b, r, r] - em_self_c2[sample, b]
                    mass += w_rr
                    delta += w_rr * d_rr
                    mix += w_rr * _mix_log_bf(d_rr, log_stay, log_switch)
                for j in range(s):
                    if j == r:
                        continue
                    w_rj = cavity[sample, b, r, j] + cavity[sample, b, j, r]
                    if w_rj > 0.0:
                        d_rj = em_full[sample, b, r, j] - em_unc[sample, b, j]
                        mass += w_rj
                        delta += w_rj * d_rj
                        mix += w_rj * _mix_log_bf(d_rj, log_stay, log_switch)
            car_mass[r, b] = mass
            delta_own[r, b] = delta
            delta_mix[r, b] = mix
    return car_mass, delta_own, delta_mix


def cavity_workspace_bytes(samples: int, sites: int, blocks: int, founders: int, threads: int = 1) -> int:
    """Peak additional bytes of the cavity-zipper HMM: GL/mask slices, em_full and cav (two N x B x S x S
    arrays, zero third 4D tensor), em_unc, thread forward buffers and refit outputs."""
    s = int(founders) + 1
    active = min(int(samples), max(1, int(threads)))
    slices = int(samples) * int(sites) * (3 * 8 + 1)
    grids = 2 * 8 * int(samples) * int(blocks) * s * s
    code2 = 8 * int(samples) * int(blocks) * (s + 1)
    scratch = 8 * int(blocks) * s * s * active
    outputs = 3 * 8 * int(founders) * int(sites)
    return slices + grids + code2 + scratch + outputs
