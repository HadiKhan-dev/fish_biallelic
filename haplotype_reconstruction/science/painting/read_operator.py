"""Site tables and compiled bin matrices of the painting read state."""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel, ro_view, sigs
from ..shared.observation import misread_ordered, miss_class_ratios
from ..shared.yield_loss import _BB_LGAMMA_INV_MIN, betabinom_log_pq
from .hmm_core import apply_bin as apply_bin
from .parameters import FOREIGN_BACKGROUND_PRIOR
from .read_factor import (
    MATRIX_CHUNK_BINS,
    _untempered_ratios,
    configuration_weights,
    donor_ratio,
    own_count_ratios,
    pair_representatives,
    unordered_pair_representatives,
)

# Bin bounds, unordered pairs, allele codes and probabilities, class operators and laws, bypassed rows and site factors.
_TAPE = "(i64[1]*4, i64[2], f64[2], f64[4], f64[3], b[1], f64[4])"
# Compact site factors: each allele of a site is coded 0 (REF), 1 (ALT), 2 (an uncalled named class's fill, one value
# per site) or 3 (BACKGROUND's law, the cohort ALT frequency); 16 ordered code pairs and one repeated uncalled named
# label (two copies of one uncalled founder share one physical allele). A constant number of rows whatever K.
ALLELE_FACTOR_ROWS = 17


def donor_prior(n_labels: int, background_prior: float = FOREIGN_BACKGROUND_PRIOR) -> np.ndarray:
    """float64[D]: founder-invariant donor arrival prior pi_d (uniform (1 - w_bg) / K across K named founders and
    w_bg on BACKGROUND; [1.0] when K == 0)."""
    named = int(n_labels) - 1
    pi_d = np.empty(int(n_labels), dtype=np.float64)
    if named > 0:
        bg_w = float(background_prior)
        pi_d[:named] = (1.0 - bg_w) / float(named)
        pi_d[named] = bg_w
    elif int(n_labels) == 1:
        pi_d[0] = 1.0
    return pi_d


@kernel(overloads=sigs("f64, f64, i64"), cache=True, nogil=True)
def _beta_binomial_log_prefix(mean, inverse_concentration, maximum_depth):
    """3-row beta-binomial log-ratio prefix matching science.evidence.read_model.emission.prefix[:3].

    Rows: sum_{j<n} log(m + j c), sum_{j<n} log(1 - m + j c), sum_{j<n} log1p(j c) for n = 0..maximum_depth.
    Exact at the binomial limit c = 0. Self-contained so science.painting does not pull read_model.emission into
    painting's warm-up kernel closure (I06 / architecture layers).
    """
    out = np.zeros((3, maximum_depth + 1), dtype=np.float64)
    for j in range(maximum_depth):
        shift = j * inverse_concentration
        out[0, j + 1] = out[0, j] + math.log(mean + shift)
        out[1, j + 1] = out[1, j] + math.log(1.0 - mean + shift)
        out[2, j + 1] = out[2, j] + math.log1p(shift)
    return out


# Cap the per-thread Beta-Binomial prefix table to match science.shared.yield_loss.betabinom_log_pq (O(1) RAM),
# widening dynamically up to _HET_GAMMA_DYNAMIC_MAX_DEPTH (~384 KB/thread) when many cells exceed 2048 (F110).
HET_GAMMA_TABLE_DEPTH = 2048
_HET_GAMMA_DYNAMIC_MAX_DEPTH = 16384
# P8-01: keep scaled heterozygous read factors finite and well below float64 overflow in _untempered_ratios / _walk.
_MAX_GAMMA_KAPPA = 1e290
_MAX_SITE_FACTOR_HET = 1e190
_GAMMA_G1_SWITCH = _MAX_SITE_FACTOR_HET / _MAX_GAMMA_KAPPA


@kernel(
    overloads=sigs(
        "f64[3], b[2], f64[1], f64, b[1], b[1], f64[2]",
        "i32[3], b[2], f64[1], f64, b[1], b[1], f64[2]",
    ),
    cache=True, parallel=True, nogil=True,
)
def _het_gamma_table(counts, seen, het_q, het_inv, apply_gamma, is_override, out):
    """Compute per-(sample, site) heterozygote anchoring factor gamma(s, t) = P_Bin(0.5) / P_BB(het_q[s], het_inv).

    Eliminates phantom heterozygous drift on clean homozygotes when read_model fits bal != 0.5 or het_inv > 0
    while class_lik normalizes against symmetric Bin(0.5). Exact 1.0 when apply_gamma[s] is False, site is
    unseen, is_override[t] is True, depth == 0, or (het_q[s] == 0.5 and het_inv <= 0). Uses inline Binomial when
    ``het_inv <= 0`` (zero table allocation), caps the prefix table at ``HET_GAMMA_TABLE_DEPTH = 2048``, and falls
    back to ``math.lgamma`` for depths above 2048 (matching ``science.shared.yield_loss.betabinom_log_pq``).
    """
    samples, sites = seen.shape
    log_half = math.log(0.5)
    inv_c = het_inv if (het_inv > 0.0 and math.isfinite(het_inv)) else 0.0
    for s in prange(samples):
        if not apply_gamma[s]:
            for t in range(sites):
                out[s, t] = 1.0
            continue
        q = het_q[s]
        if not (0.0 < q < 1.0) or (q == 0.5 and inv_c == 0.0):
            for t in range(sites):
                out[s, t] = 1.0
            continue
        log_q = math.log(q)
        log_1mq = math.log1p(-q)
        if inv_c == 0.0:
            for t in range(sites):
                if not seen[s, t] or is_override[t]:
                    out[s, t] = 1.0
                    continue
                ref_i = np.int64(counts[s, t, 0])
                alt_i = np.int64(counts[s, t, 1])
                dp_i = ref_i + alt_i
                if dp_i <= 0 or ref_i < 0 or alt_i < 0:
                    out[s, t] = 1.0
                    continue
                log_bb = float(alt_i) * log_q + float(ref_i) * log_1mq
                log_g = float(dp_i) * log_half - log_bb
                if log_g > 700.0:
                    log_g = 700.0
                elif log_g < -700.0:
                    log_g = -700.0
                out[s, t] = math.exp(log_g)
            continue
        deepest = np.int64(0)
        deep_count = np.int64(0)
        for t in range(sites):
            if seen[s, t] and not is_override[t]:
                ref_i = np.int64(counts[s, t, 0])
                alt_i = np.int64(counts[s, t, 1])
                if ref_i >= 0 and alt_i >= 0:
                    dp_i = ref_i + alt_i
                    if dp_i > deepest:
                        deepest = dp_i
                    if dp_i > HET_GAMMA_TABLE_DEPTH:
                        deep_count += 1
        if deepest <= HET_GAMMA_TABLE_DEPTH:
            table_depth = deepest
        else:
            dyn_cap = deepest if deepest <= _HET_GAMMA_DYNAMIC_MAX_DEPTH else np.int64(_HET_GAMMA_DYNAMIC_MAX_DEPTH)
            if deep_count * 3 > dyn_cap - HET_GAMMA_TABLE_DEPTH:
                table_depth = dyn_cap
            else:
                table_depth = np.int64(HET_GAMMA_TABLE_DEPTH)
        pref = _beta_binomial_log_prefix(q, inv_c, table_depth)
        use_lgamma = deepest > table_depth and inv_c >= _BB_LGAMMA_INV_MIN
        conc = 0.0
        a = 0.0
        b = 0.0
        lg_a = 0.0
        lg_b = 0.0
        lg_c = 0.0
        if use_lgamma:
            conc = 1.0 / inv_c
            a = q * conc
            b = (1.0 - q) * conc
            if conc > 0.0 and a > 0.0 and b > 0.0 and math.isfinite(conc):
                lg_a = math.lgamma(a)
                lg_b = math.lgamma(b)
                lg_c = math.lgamma(conc)
                if not (math.isfinite(lg_a) and math.isfinite(lg_b) and math.isfinite(lg_c)):
                    use_lgamma = False
            else:
                use_lgamma = False
        for t in range(sites):
            if not seen[s, t] or is_override[t]:
                out[s, t] = 1.0
                continue
            ref_i = np.int64(counts[s, t, 0])
            alt_i = np.int64(counts[s, t, 1])
            dp_i = ref_i + alt_i
            if dp_i <= 0 or ref_i < 0 or alt_i < 0 or dp_i > deepest:
                out[s, t] = 1.0
                continue
            if dp_i <= table_depth:
                log_bb = pref[0, alt_i] + pref[1, ref_i] - pref[2, dp_i]
            elif use_lgamma:
                log_bb = (
                    (math.lgamma(float(alt_i) + a) - lg_a)
                    + (math.lgamma(float(ref_i) + b) - lg_b)
                    + (lg_c - math.lgamma(float(dp_i) + conc))
                )
            elif inv_c < _BB_LGAMMA_INV_MIN:
                log_bb = betabinom_log_pq(alt_i, ref_i, q, 1.0 - q, inv_c, 0.0, 0.0)
            elif ref_i == 0:
                log_bb = log_q
            elif alt_i == 0:
                log_bb = log_1mq
            else:
                log_bb = -np.inf
            log_g = float(dp_i) * log_half - log_bb
            if log_g > 700.0:
                log_g = 700.0
            elif log_g < -700.0:
                log_g = -700.0
            out[s, t] = math.exp(log_g)


def het_gamma_table(counts, seen, het_q, het_inv, apply_gamma, is_override=None, *, gamma_weight=None) -> np.ndarray:
    """float64[N, L]: read_model heterozygote anchoring factor gamma(s, t) (exact 1.0 where inactive).

    ``is_override`` may be a boolean site mask or continuous per-site override weights ``w_override`` in ``[0, 1]``
    (D08-19); continuous weights smoothly interpolate ``gamma`` toward ``1.0`` via
    ``eff = gamma_weight * (1 - w_override)``, ``out = eff * gamma + (1 - eff)``.
    """
    seen_arr = np.require(seen, dtype=np.bool_, requirements=("C", "W"))
    samples, sites = seen_arr.shape
    apply_arr = np.require(apply_gamma, dtype=np.bool_, requirements=("C", "W"))
    if samples == 0 or sites == 0 or not bool(np.any(apply_arr)):
        return np.ones((samples, sites), dtype=np.float64)
    counts_arr = (
        np.require(counts, dtype=np.int32, requirements=("C", "W"))
        if isinstance(counts, np.ndarray) and counts.dtype == np.int32
        else np.require(counts, dtype=np.float64, requirements=("C", "W"))
    )
    q_arr = (
        np.full(samples, 0.5, dtype=np.float64)
        if het_q is None
        else np.require(het_q, dtype=np.float64, requirements=("C", "W"))
    )
    site_keep: np.ndarray | None = None
    if is_override is None:
        ov_arr = np.zeros(sites, dtype=np.bool_)
    else:
        ov_raw = np.asarray(is_override)
        if ov_raw.dtype == np.bool_:
            ov_arr = np.require(ov_raw, dtype=np.bool_, requirements=("C", "W"))
        else:
            ov_f = np.clip(np.asarray(ov_raw, dtype=np.float64), 0.0, 1.0)
            ov_arr = np.require(ov_f >= 1.0, dtype=np.bool_, requirements=("C", "W"))
            site_keep = 1.0 - ov_f
    out = np.empty((samples, sites), dtype=np.float64)
    with bounded_team(samples):
        _het_gamma_table(counts_arr, seen_arr, q_arr, float(het_inv), apply_arr, ov_arr, out)
    if gamma_weight is not None or site_keep is not None:
        # Linear interpolation of the fixed-depth count laws in probability space across both sample
        # sharing weights and continuous site-class override weights (D08-19).
        if gamma_weight is not None and site_keep is not None:
            eff = np.asarray(gamma_weight, dtype=np.float64)[:, None] * site_keep[None, :]
        elif gamma_weight is not None:
            eff = np.asarray(gamma_weight, dtype=np.float64)[:, None]
        else:
            assert site_keep is not None
            eff = site_keep[None, :]
        out *= eff
        out += 1.0 - eff
    return out


@kernel(
    overloads=(
        "f64[4], f64[3], b[2], f64[2], f64[3], f64[2], f64, i64[2], i64[1]*2, "
        "f64[3], f64[1]*2, b[1], f64[4], f64, f64[1], f64, f64[2]"
    ),
    cache=True, parallel=True, nogil=True,
)
def _site_factors(class_lik, law, seen, alt, gl, cohort, epsilon, codes, first, second, counts, error, loss,
                  bypass, out, allele_misread, miss, homozygote_factor, gamma_site):
    """Build the sites' GL ratios in parallel. ``gl`` are the likelihoods through the allele-loss channel (L_m) and
    ``miss`` [sites] the sites' signed rates: a missed cell's class factors are those of the surviving allele's
    homozygote (miss_class_ratios). Optional ``gamma_site`` [N, L] (empty when inactive) anchors heterozygous
    configurations (1, 2) against read_model's Beta-Binomial GLs before miss_class_ratios."""
    samples, sites, rows, width = out.shape
    own = law.shape[2]
    named = len(alt) - 1
    has_gamma = gamma_site.size > 0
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
        if has_gamma:
            g = gamma_site[s, t]
            if g != 1.0 and g1 > 0.0:
                max_k = 0.0
                for c in range(width):
                    if kappa[1, c] > max_k:
                        max_k = kappa[1, c]
                    if kappa[2, c] > max_k:
                        max_k = kappa[2, c]
                cap = (_MAX_SITE_FACTOR_HET / g1) if g1 > _GAMMA_G1_SWITCH else _MAX_GAMMA_KAPPA
                g_eff = g
                if max_k > 0.0 and ((max_k > 1.0 and g > cap / max_k) or (max_k <= 1.0 and max_k * g > cap)):
                    g_eff = cap / max_k
                for c in range(width):
                    kappa[1, c] *= g_eff
                    kappa[2, c] *= g_eff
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


@kernel(overloads="f64[4]*2, i64*4, i64[1], f64[3], f64[2]", cache=True, inline="always", nogil=True)
def _precompose_bin_runs_seg(transition, factors, s, b0, b1, max_steps, obs_sites, t_comp, t_buf):
    """Pre-compose up to ``max_steps`` observed-site steps from ``[b0, b1)``, returning ``(n_steps, next_t)``.

    Compresses arbitrary-length runs of unit-factor (unobserved) sites in bounded O(max_steps) thread-local memory
    so bins longer than ``_BIN_TEMPER_MAX_SITES`` never fall back to per-pair site-by-site walks (F109).
    """
    n_rows = factors.shape[2]
    width = factors.shape[3]
    n_steps = np.int64(0)
    has_acc = False
    t = b0
    while t < b1:
        is_unit = True
        for r_i in range(n_rows):
            for c_i in range(width):
                if factors[s, t, r_i, c_i] != 1.0:
                    is_unit = False
                    break
            if not is_unit:
                break
        if not has_acc:
            for i in range(width):
                for j in range(width):
                    t_comp[n_steps, i, j] = transition[t, s, i, j]
            has_acc = True
        else:
            for i in range(width):
                for j in range(width):
                    acc = 0.0
                    for m_i in range(width):
                        acc += t_comp[n_steps, i, m_i] * transition[t, s, m_i, j]
                    t_buf[i, j] = acc
            for i in range(width):
                for j in range(width):
                    t_comp[n_steps, i, j] = t_buf[i, j]
        t += 1
        if not is_unit:
            obs_sites[n_steps] = t - 1
            n_steps += 1
            has_acc = False
            if n_steps >= max_steps:
                break
    if has_acc:
        obs_sites[n_steps] = -1
        n_steps += 1
    return n_steps, t


@kernel(overloads="f64[4]*2, i64*3, i64[1], f64[3], f64[2]", cache=True, inline="always", nogil=True)
def _precompose_bin_runs(transition, factors, s, b0, b1, obs_sites, t_comp, t_buf):
    """Pre-compose runs of unit-factor (unobserved) site transitions for one (sample, bin) once across all pairs.

    Returns ``n_steps``: for each ``k < n_steps``, ``t_comp[k]`` holds the composed transition matrix and
    ``obs_sites[k]`` holds the non-unit site index ``t >= 0`` (or ``-1`` for a trailing unit-only run).
    """
    n_steps, _ = _precompose_bin_runs_seg(
        transition, factors, s, b0, b1, np.int64(len(obs_sites) - 1), obs_sites, t_comp, t_buf
    )
    return n_steps


# Callers may pass a strided input row and scratch matrix (views into larger work arrays).
@kernel(
    overloads=sigs(
        "TAPE, i64*3, f64[1]*2, f64[2]",
        "TAPE, i64*3, f64[1]:A, f64[1], f64[2]:A",
        TAPE=_TAPE,
    ),
    cache=True, nogil=True,
)
def _walk(tape, s, p, b, v, out, work):
    """Apply a bin's untempered sites in backward (adjoint) order, keeping exact support and a separate log scale."""
    starts, stops, first, second, codes, alt, transition, _, _, factors = tape
    width = len(v)
    x, y = first[p], second[p]
    repeated_named = x == y and x < len(alt) - 1
    current, moved = work[0], work[1]
    weighted = work[2]
    current[:] = v
    lg = 0.0
    start, stop = starts[b], stops[b]
    for offset in range(stop - start):
        t = stop - 1 - offset
        table = np.int64(p)
        if codes.size:
            first_code = codes[t, x]
            table = 4 * first_code + codes[t, y]
            if repeated_named and first_code == 2:
                table = ALLELE_FACTOR_ROWS - 1
        factor = factors[s, t, table]
        for j in range(width):
            weighted[j] = factor[j] * current[j]
        for i in range(width):
            value = 0.0
            for j in range(width):
                value += transition[t, s, i, j] * weighted[j]
            moved[i] = value
        top = 0.0
        for j in range(width):
            top = max(top, moved[j])
        if top == 0.0:
            out[:] = 0.0
            return lg
        if top < 1e-100 or top > 1e100 or offset + 1 == stop - start:
            lg += math.log(top)
            for j in range(width):
                moved[j] /= top
        current, moved = moved, current
    out[:] = current
    return lg


@kernel(
    overloads=sigs(
        "TAPE, i64*3, f64[1]*2, f64[2]",
        "TAPE, i64*3, f64[1]:A, f64[1], f64[2]:A",
        TAPE=_TAPE,
    ),
    cache=True, nogil=True,
)
def _walk_forward(tape, s, p, b, v, out, work):
    """Apply a bin's untempered sites in forward order (v @ U_b) for the mirror-symmetric backward D5P carry."""
    starts, stops, first, second, codes, alt, transition, _, _, factors = tape
    width = len(v)
    x, y = first[p], second[p]
    repeated_named = x == y and x < len(alt) - 1
    current, moved = work[0], work[1]
    current[:] = v
    lg = 0.0
    start, stop = starts[b], stops[b]
    for t in range(start, stop):
        table = np.int64(p)
        if codes.size:
            first_code = codes[t, x]
            table = 4 * first_code + codes[t, y]
            if repeated_named and first_code == 2:
                table = ALLELE_FACTOR_ROWS - 1
        factor = factors[s, t, table]
        for j in range(width):
            value = 0.0
            for i in range(width):
                value += current[i] * transition[t, s, i, j]
            moved[j] = value * factor[j]
        top = 0.0
        for j in range(width):
            top = max(top, moved[j])
        if top == 0.0:
            out[:] = 0.0
            return lg
        if top < 1e-100 or top > 1e100 or t + 1 == stop:
            lg += math.log(top)
            for j in range(width):
                moved[j] /= top
        current, moved = moved, current
    out[:] = current
    return lg


@kernel(overloads=sigs("TAPE, i64[2], b[2], i64[1], f64[4], f64[3]", TAPE=_TAPE), cache=True, parallel=True, nogil=True)
def _untempered_rows(tape, representative, swapped, swap_perm, rows, logs):
    """Apply each untempered adjoint to one in parallel over sample and bin chunks for the D5P carry."""
    starts, stops, first, second, codes, alt, transition, _, bypass, factors = tape
    samples, pairs, bins, width = rows.shape
    chunks = (bins + MATRIX_CHUNK_BINS - 1) // MATRIX_CHUNK_BINS
    for task in prange(samples * chunks):
        s, chunk = np.int64(task // chunks), np.int64(task % chunks)
        b_start = chunk * MATRIX_CHUNK_BINS
        b_stop = min(bins, (chunk + 1) * MATRIX_CHUNK_BINS)
        max_len = 0
        if not bypass[s]:
            for b in range(b_start, b_stop):
                blen = stops[b] - starts[b]
                if blen > max_len:
                    max_len = blen
        seg_cap = max_len if max_len <= _BIN_TEMPER_MAX_SITES else np.int64(_BIN_TEMPER_MAX_SITES)
        obs_sites = np.empty(seg_cap + 1, dtype=np.int64) if seg_cap > 0 else np.empty(0, dtype=np.int64)
        t_comp = np.empty((seg_cap + 1, width, width)) if seg_cap > 0 else np.empty((0, 0, 0))
        t_buf = np.empty((width, width))
        work = np.empty((3, width))
        for b in range(b_start, b_stop):
            b0 = starts[b]
            b1 = stops[b]
            blen = b1 - b0
            if bypass[s] or blen <= 0:
                for p in range(pairs):
                    if bypass[s]:
                        rows[s, p, b] = 0.0
                        rows[s, p, b, 0] = 1.0
                        logs[s, p, b] = 0.0
                    else:
                        rows[s, p, b] = 1.0
                        logs[s, p, b] = 0.0
                continue
            n_steps, next_t = _precompose_bin_runs_seg(
                transition, factors, s, b0, b1, seg_cap, obs_sites, t_comp, t_buf
            )
            if next_t >= b1:
                for p in range(pairs):
                    r = representative[p, b] if representative.size else p
                    if r != p:
                        if swapped[p, b]:
                            for c in range(width):
                                rows[s, p, b, c] = rows[s, r, b, swap_perm[c]]
                        else:
                            rows[s, p, b] = rows[s, r, b]
                        logs[s, p, b] = logs[s, r, b]
                        continue
                    x, y = first[p], second[p]
                    repeated_named = x == y and x < len(alt) - 1
                    current, moved, weighted = work[0], work[1], work[2]
                    for c in range(width):
                        current[c] = 1.0
                    lg = 0.0
                    zeroed = False
                    for step_off in range(n_steps):
                        k = n_steps - 1 - step_off
                        t = obs_sites[k]
                        if t >= 0:
                            table = np.int64(p)
                            if codes.size:
                                fc = codes[t, x]
                                table = ALLELE_FACTOR_ROWS - 1 if repeated_named and fc == 2 else 4 * fc + codes[t, y]
                            for j in range(width):
                                weighted[j] = factors[s, t, table, j] * current[j]
                        else:
                            for j in range(width):
                                weighted[j] = current[j]
                        for i in range(width):
                            val = 0.0
                            for j in range(width):
                                val += t_comp[k, i, j] * weighted[j]
                            moved[i] = val
                        top = 0.0
                        for j in range(width):
                            if moved[j] > top:
                                top = moved[j]
                        if top == 0.0:
                            for c in range(width):
                                rows[s, p, b, c] = 0.0
                            logs[s, p, b] = lg
                            zeroed = True
                            break
                        if top < 1e-100 or top > 1e100 or k == 0:
                            lg += math.log(top)
                            inv_top = 1.0 / top
                            for j in range(width):
                                moved[j] *= inv_top
                        current, moved = moved, current
                    if not zeroed:
                        for c in range(width):
                            rows[s, p, b, c] = current[c]
                        logs[s, p, b] = lg
            else:
                # Multi-segment bin (> _BIN_TEMPER_MAX_SITES observed sites): record segment boundaries,
                # then walk segments in reverse order carrying each representative pair's state.
                max_segs = (blen + seg_cap - 1) // seg_cap + 2
                seg_bounds = np.empty(max_segs, dtype=np.int64)
                seg_bounds[0] = b0
                seg_bounds[1] = next_t
                n_segs = np.int64(1)
                cur_t = next_t
                while cur_t < b1:
                    _, cur_t = _precompose_bin_runs_seg(
                        transition, factors, s, cur_t, b1, seg_cap, obs_sites, t_comp, t_buf
                    )
                    n_segs += 1
                    seg_bounds[n_segs] = cur_t
                rep_pairs = np.empty(pairs, dtype=np.int64)
                n_rep = np.int64(0)
                for p in range(pairs):
                    r = representative[p, b] if representative.size else p
                    if r == p:
                        rep_pairs[n_rep] = p
                        n_rep += 1
                cur_all = np.ones((n_rep, width), dtype=np.float64)
                lg_all = np.zeros(n_rep, dtype=np.float64)
                zero_all = np.zeros(n_rep, dtype=np.bool_)
                for s_off in range(n_segs):
                    seg_i = n_segs - 1 - s_off
                    ns_seg, _ = _precompose_bin_runs_seg(
                        transition, factors, s, seg_bounds[seg_i], seg_bounds[seg_i + 1],
                        seg_cap, obs_sites, t_comp, t_buf
                    )
                    is_last = seg_i == 0
                    for ri in range(n_rep):
                        if zero_all[ri]:
                            continue
                        p = rep_pairs[ri]
                        x, y = first[p], second[p]
                        repeated_named = x == y and x < len(alt) - 1
                        current, moved, weighted = work[0], work[1], work[2]
                        for c in range(width):
                            current[c] = cur_all[ri, c]
                        lg = lg_all[ri]
                        for step_off in range(ns_seg):
                            k = ns_seg - 1 - step_off
                            t = obs_sites[k]
                            if t >= 0:
                                table = np.int64(p)
                                if codes.size:
                                    fc = codes[t, x]
                                    table = ALLELE_FACTOR_ROWS - 1 if repeated_named and fc == 2 else 4 * fc + codes[t, y]
                                for j in range(width):
                                    weighted[j] = factors[s, t, table, j] * current[j]
                            else:
                                for j in range(width):
                                    weighted[j] = current[j]
                            for i in range(width):
                                val = 0.0
                                for j in range(width):
                                    val += t_comp[k, i, j] * weighted[j]
                                moved[i] = val
                            top = 0.0
                            for j in range(width):
                                if moved[j] > top:
                                    top = moved[j]
                            if top == 0.0:
                                for c in range(width):
                                    cur_all[ri, c] = 0.0
                                lg_all[ri] = lg
                                zero_all[ri] = True
                                break
                            if top < 1e-100 or top > 1e100 or (is_last and k == 0):
                                lg += math.log(top)
                                inv_top = 1.0 / top
                                for j in range(width):
                                    moved[j] *= inv_top
                            current, moved = moved, current
                        if not zero_all[ri]:
                            for c in range(width):
                                cur_all[ri, c] = current[c]
                            lg_all[ri] = lg
                ri = np.int64(0)
                for p in range(pairs):
                    r = representative[p, b] if representative.size else p
                    if r == p:
                        for c in range(width):
                            rows[s, p, b, c] = cur_all[ri, c]
                        logs[s, p, b] = lg_all[ri]
                        ri += 1
                    else:
                        if swapped[p, b]:
                            for c in range(width):
                                rows[s, p, b, c] = rows[s, r, b, swap_perm[c]]
                        else:
                            rows[s, p, b] = rows[s, r, b]
                        logs[s, p, b] = logs[s, r, b]


@kernel(
    overloads=sigs("TAPE, f64[3], i64[2], b[2], i64[1], f64[4], f64[3]", TAPE=_TAPE),
    cache=True, parallel=True, nogil=True,
)
def _untempered_cols(tape, law_entry, representative, swapped, swap_perm, cols, col_logs):
    """Apply each bin's untempered operator forward to ``law_entry[s, b]`` for mirror-symmetric backward D5P carry."""
    starts, stops, first, second, codes, alt, transition, _, bypass, factors = tape
    samples, pairs, bins, width = cols.shape
    chunks = (bins + MATRIX_CHUNK_BINS - 1) // MATRIX_CHUNK_BINS
    for task in prange(samples * chunks):
        s, chunk = np.int64(task // chunks), np.int64(task % chunks)
        b_start = chunk * MATRIX_CHUNK_BINS
        b_stop = min(bins, (chunk + 1) * MATRIX_CHUNK_BINS)
        max_len = 0
        if not bypass[s]:
            for b in range(b_start, b_stop):
                blen = stops[b] - starts[b]
                if blen > max_len:
                    max_len = blen
        seg_cap = max_len if max_len <= _BIN_TEMPER_MAX_SITES else np.int64(_BIN_TEMPER_MAX_SITES)
        obs_sites = np.empty(seg_cap + 1, dtype=np.int64) if seg_cap > 0 else np.empty(0, dtype=np.int64)
        t_comp = np.empty((seg_cap + 1, width, width)) if seg_cap > 0 else np.empty((0, 0, 0))
        t_buf = np.empty((width, width))
        work = np.empty((3, width))
        for b in range(b_start, b_stop):
            b0 = starts[b]
            b1 = stops[b]
            blen = b1 - b0
            if bypass[s] or blen <= 0:
                for p in range(pairs):
                    if bypass[s]:
                        cols[s, p, b] = 0.0
                        cols[s, p, b, 0] = 1.0
                        col_logs[s, p, b] = 0.0
                    else:
                        for c in range(width):
                            cols[s, p, b, c] = law_entry[s, b, c]
                        col_logs[s, p, b] = 0.0
                continue
            n_steps, next_t = _precompose_bin_runs_seg(
                transition, factors, s, b0, b1, seg_cap, obs_sites, t_comp, t_buf
            )
            if next_t >= b1:
                for p in range(pairs):
                    r = representative[p, b] if representative.size else p
                    if r != p:
                        if swapped[p, b]:
                            for c in range(width):
                                cols[s, p, b, c] = cols[s, r, b, swap_perm[c]]
                        else:
                            cols[s, p, b] = cols[s, r, b]
                        col_logs[s, p, b] = col_logs[s, r, b]
                        continue
                    x, y = first[p], second[p]
                    repeated_named = x == y and x < len(alt) - 1
                    current, moved = work[0], work[1]
                    for c in range(width):
                        current[c] = law_entry[s, b, c]
                    lg = 0.0
                    zeroed = False
                    for k in range(n_steps):
                        t = obs_sites[k]
                        table = np.int64(p)
                        if t >= 0 and codes.size:
                            fc = codes[t, x]
                            table = ALLELE_FACTOR_ROWS - 1 if repeated_named and fc == 2 else 4 * fc + codes[t, y]
                        for j in range(width):
                            val = 0.0
                            for i in range(width):
                                val += current[i] * t_comp[k, i, j]
                            moved[j] = val * factors[s, t, table, j] if t >= 0 else val
                        top = 0.0
                        for j in range(width):
                            if moved[j] > top:
                                top = moved[j]
                        if top == 0.0:
                            for c in range(width):
                                cols[s, p, b, c] = 0.0
                            col_logs[s, p, b] = lg
                            zeroed = True
                            break
                        if top < 1e-100 or top > 1e100 or k + 1 == n_steps:
                            lg += math.log(top)
                            inv_top = 1.0 / top
                            for j in range(width):
                                moved[j] *= inv_top
                        current, moved = moved, current
                    if not zeroed:
                        for c in range(width):
                            cols[s, p, b, c] = current[c]
                        col_logs[s, p, b] = lg
            else:
                rep_pairs = np.empty(pairs, dtype=np.int64)
                n_rep = np.int64(0)
                for p in range(pairs):
                    r = representative[p, b] if representative.size else p
                    if r == p:
                        rep_pairs[n_rep] = p
                        n_rep += 1
                cur_all = np.empty((n_rep, width), dtype=np.float64)
                for ri in range(n_rep):
                    for c in range(width):
                        cur_all[ri, c] = law_entry[s, b, c]
                lg_all = np.zeros(n_rep, dtype=np.float64)
                zero_all = np.zeros(n_rep, dtype=np.bool_)
                cur_t = b0
                seg_n = n_steps
                seg_next = next_t
                while True:
                    is_last = seg_next >= b1
                    for ri in range(n_rep):
                        if zero_all[ri]:
                            continue
                        p = rep_pairs[ri]
                        x, y = first[p], second[p]
                        repeated_named = x == y and x < len(alt) - 1
                        current, moved = work[0], work[1]
                        for c in range(width):
                            current[c] = cur_all[ri, c]
                        lg = lg_all[ri]
                        for k in range(seg_n):
                            t = obs_sites[k]
                            table = np.int64(p)
                            if t >= 0 and codes.size:
                                fc = codes[t, x]
                                table = ALLELE_FACTOR_ROWS - 1 if repeated_named and fc == 2 else 4 * fc + codes[t, y]
                            for j in range(width):
                                val = 0.0
                                for i in range(width):
                                    val += current[i] * t_comp[k, i, j]
                                moved[j] = val * factors[s, t, table, j] if t >= 0 else val
                            top = 0.0
                            for j in range(width):
                                if moved[j] > top:
                                    top = moved[j]
                            if top == 0.0:
                                for c in range(width):
                                    cur_all[ri, c] = 0.0
                                lg_all[ri] = lg
                                zero_all[ri] = True
                                break
                            if top < 1e-100 or top > 1e100 or (is_last and k + 1 == seg_n):
                                lg += math.log(top)
                                inv_top = 1.0 / top
                                for j in range(width):
                                    moved[j] *= inv_top
                            current, moved = moved, current
                        if not zero_all[ri]:
                            for c in range(width):
                                cur_all[ri, c] = current[c]
                            lg_all[ri] = lg
                    if is_last:
                        break
                    cur_t = seg_next
                    seg_n, seg_next = _precompose_bin_runs_seg(
                        transition, factors, s, cur_t, b1, seg_cap, obs_sites, t_comp, t_buf
                    )
                ri = np.int64(0)
                for p in range(pairs):
                    r = representative[p, b] if representative.size else p
                    if r == p:
                        for c in range(width):
                            cols[s, p, b, c] = cur_all[ri, c]
                        col_logs[s, p, b] = lg_all[ri]
                        ri += 1
                    else:
                        if swapped[p, b]:
                            for c in range(width):
                                cols[s, p, b, c] = cols[s, r, b, swap_perm[c]]
                        else:
                            cols[s, p, b] = cols[s, r, b]
                        col_logs[s, p, b] = col_logs[s, r, b]


@kernel(overloads="f32[5], f64[2]*2, f64[4], f64[3], f64[4], f64[3], f64[3]*2, f64[3]", cache=True, parallel=True, nogil=True)
def carry_correction(matrix, weight, initial, rows, logs, cols, col_logs, law_entry, law_exit, scale):
    """Mirror-symmetric D5P second pass: averages forward and backward tempered bin-scale corrections."""
    samples, pairs, bins, width = rows.shape
    perm = np.arange(width)
    for task in prange(samples * pairs):
        s, p = np.int64(task // pairs), np.int64(task % pairs)
        fwd_delta = np.empty(bins, dtype=np.float64)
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
                fwd_delta[b] = weight[s, b] * (math.log(untempered) + logs[s, p, b]) - math.log(tempered)
            else:
                fwd_delta[b] = scale[s, p, b]
            if tempered > 0.0:
                inv_tm = 1.0 / tempered
                for c in range(width):
                    law[c] = moved[c] * inv_tm
        u = np.ones(width, dtype=np.float64)
        u_norm = np.empty(width, dtype=np.float64)
        for rev_i in range(bins):
            b = bins - 1 - rev_i
            norm_u = 0.0
            for c in range(width):
                norm_u += law_exit[s, b, c] * u[c]
            if norm_u > 0.0:
                inv_n = 1.0 / norm_u
                for c in range(width):
                    u_norm[c] = u[c] * inv_n
            else:
                for c in range(width):
                    u_norm[c] = u[c]
            apply_bin(matrix, s, p, b, False, perm, u_norm, moved, work, True)
            tempered_b, untempered_b = 0.0, 0.0
            for c in range(width):
                tempered_b += law_entry[s, b, c] * moved[c]
                untempered_b += cols[s, p, b, c] * u_norm[c]
            if tempered_b > 0.0 and untempered_b > 0.0:
                bwd_delta = weight[s, b] * (math.log(untempered_b) + col_logs[s, p, b]) - math.log(tempered_b)
            else:
                bwd_delta = scale[s, p, b]
            scale[s, p, b] = 0.5 * (fwd_delta[b] + bwd_delta)
            if tempered_b > 0.0:
                inv_tb = 1.0 / tempered_b
                for c in range(width):
                    u[c] = moved[c] * inv_tb


@kernel(
    overloads=(
        "i64, i64[1], f64[3], f64[4], i64, f64[3], b, f64, i64[2], i64[1]*2, i64, i64[1], i64, i64, f64[3], f64[2], b, b"
    ),
    cache=True,
    nogil=True,
)
def _apply_segment_trie(
    n_steps, obs_sites, t_comp, factors, s, bin_factors, use_cache, w_bin,
    codes, first, second, named, rep_pairs, n_rep, width, cur_all, gauge_all, is_first_seg, is_last_seg,
):
    """Exact adaptive micro-block prefix trie (Four-Russians) over representative pairs for one segment (F108).

    Factors repeated multi-site allele-code combinations across up to O(K^2) representative pairs into shared
    exact matrix products in L2-resident float64 scratch, keeping per-row gauges overflow/underflow-safe.
    """
    cap_nodes = n_rep // 3
    if cap_nodes > 160:
        cap_nodes = np.int64(160)
    if cap_nodes < 18:
        cap_nodes = np.int64(18)
    m_cur = np.empty((cap_nodes, width, width), dtype=np.float64)
    m_nxt = np.empty((cap_nodes, width, width), dtype=np.float64)
    g_cur = np.empty((cap_nodes, width), dtype=np.float64)
    g_nxt = np.empty((cap_nodes, width), dtype=np.float64)
    node = np.empty(n_rep, dtype=np.int64)
    next_node = np.empty(n_rep, dtype=np.int64)
    parent_of = np.empty(cap_nodes, dtype=np.int64)
    row_of = np.empty(cap_nodes, dtype=np.int64)
    seen_gen = np.zeros(cap_nodes * 18, dtype=np.int64)
    seen_id = np.empty(cap_nodes * 18, dtype=np.int64)
    step_row = np.empty(n_rep, dtype=np.int64)
    step_w = np.empty((18, width), dtype=np.float64)
    row_used = np.zeros(18, dtype=np.int64)
    g_max_node = np.empty(cap_nodes, dtype=np.float64)
    node_uniform = np.zeros(cap_nodes, dtype=np.bool_)
    moved = np.empty((width, width), dtype=np.float64)
    row_max = np.empty(width, dtype=np.float64)
    scaled_col = np.empty(width, dtype=np.float64)
    gen = np.int64(0)
    k = np.int64(0)
    first_chunk = is_first_seg
    while k < n_steps:
        k0 = k
        n_nodes = np.int64(1)
        for ri in range(n_rep):
            node[ri] = 0
        while k < n_steps:
            t = obs_sites[k]
            has_em = t >= 0
            gen += 1
            n_next = np.int64(0)
            overflow = False
            for ri in range(n_rep):
                if has_em:
                    p = rep_pairs[ri]
                    x = first[p]
                    y = second[p]
                    fc = codes[t, x]
                    rw = np.int64(ALLELE_FACTOR_ROWS - 1) if (x == y and x < named and fc == 2) else 4 * fc + codes[t, y]
                else:
                    rw = np.int64(17)
                step_row[ri] = rw
                key = node[ri] * 18 + rw
                if seen_gen[key] != gen:
                    if n_next >= cap_nodes:
                        overflow = True
                        break
                    seen_gen[key] = gen
                    seen_id[key] = n_next
                    parent_of[n_next] = node[ri]
                    row_of[n_next] = rw
                    n_next += 1
                next_node[ri] = seen_id[key]
            if overflow:
                break
            if has_em:
                for v in range(n_next):
                    rw = row_of[v]
                    if row_used[rw] != gen:
                        row_used[rw] = gen
                        if use_cache:
                            for j in range(width):
                                step_w[rw, j] = bin_factors[k, rw, j]
                        elif w_bin == 1.0:
                            for j in range(width):
                                step_w[rw, j] = factors[s, t, rw, j]
                        else:
                            for j in range(width):
                                step_w[rw, j] = factors[s, t, rw, j] ** w_bin
            if k == k0:
                for v in range(n_next):
                    rw = row_of[v]
                    for i in range(width):
                        rm = 0.0
                        if has_em:
                            for j in range(width):
                                val = t_comp[k, i, j] * step_w[rw, j]
                                m_nxt[v, j, i] = val
                                if val > rm:
                                    rm = val
                        else:
                            for j in range(width):
                                val = t_comp[k, i, j]
                                m_nxt[v, j, i] = val
                                if val > rm:
                                    rm = val
                        if rm == 0.0:
                            g_nxt[v, i] = -np.inf
                        elif rm < 1e-100 or rm > 1e100 or k + 1 == n_steps:
                            g_nxt[v, i] = math.log(rm)
                            inv_rm = 1.0 / rm
                            for j in range(width):
                                m_nxt[v, j, i] *= inv_rm
                        else:
                            g_nxt[v, i] = 0.0
            else:
                for v in range(n_next):
                    u = parent_of[v]
                    rw = row_of[v]
                    for r_idx in range(width):
                        row_max[r_idx] = 0.0
                    for j in range(width):
                        for r_idx in range(width):
                            m_nxt[v, j, r_idx] = 0.0
                        for i in range(width):
                            coeff = t_comp[k, i, j]
                            for r_idx in range(width):
                                m_nxt[v, j, r_idx] += m_cur[u, i, r_idx] * coeff
                        if has_em:
                            wj = step_w[rw, j]
                            for r_idx in range(width):
                                val = m_nxt[v, j, r_idx] * wj
                                m_nxt[v, j, r_idx] = val
                                if val > row_max[r_idx]:
                                    row_max[r_idx] = val
                        else:
                            for r_idx in range(width):
                                val = m_nxt[v, j, r_idx]
                                if val > row_max[r_idx]:
                                    row_max[r_idx] = val
                    for i in range(width):
                        top = row_max[i]
                        if top == 0.0:
                            g_nxt[v, i] = -np.inf
                        elif top < 1e-100 or top > 1e100 or k + 1 == n_steps:
                            g_nxt[v, i] = g_cur[u, i] + math.log(top)
                            inv_top = 1.0 / top
                            for j in range(width):
                                m_nxt[v, j, i] *= inv_top
                        else:
                            g_nxt[v, i] = g_cur[u, i]
            m_cur, m_nxt = m_nxt, m_cur
            g_cur, g_nxt = g_nxt, g_cur
            node, next_node = next_node, node
            n_nodes = n_next
            k += 1
        if k < n_steps:
            # Normalize every nonzero column of m_cur on trie overflow so chunk-exit entries have
            # max == 1.0 before scaling by exp(gm - g_hi) or combining into cur_all.
            for u in range(n_nodes):
                for i in range(width):
                    if not math.isfinite(g_cur[u, i]):
                        continue
                    top = 0.0
                    for j in range(width):
                        val = m_cur[u, j, i]
                        if val > top:
                            top = val
                    if top == 0.0:
                        g_cur[u, i] = -np.inf
                    elif top != 1.0:
                        g_cur[u, i] += math.log(top)
                        inv_top = 1.0 / top
                        for j in range(width):
                            m_cur[u, j, i] *= inv_top
        final_step = is_last_seg and (k == n_steps)
        if first_chunk:
            for ri in range(n_rep):
                u = node[ri]
                for j in range(width):
                    for i in range(width):
                        cur_all[ri, j, i] = m_cur[u, j, i]
                for i in range(width):
                    gauge_all[ri, i] = g_cur[u, i]
            first_chunk = False
        else:
            for u in range(n_nodes):
                g_hi = -np.inf
                g_lo = np.inf
                for m_i in range(width):
                    gm = g_cur[u, m_i]
                    if math.isfinite(gm):
                        if gm > g_hi:
                            g_hi = gm
                        if gm < g_lo:
                            g_lo = gm
                if not math.isfinite(g_hi):
                    g_max_node[u] = -np.inf
                    node_uniform[u] = True
                    for j in range(width):
                        for m_i in range(width):
                            m_cur[u, j, m_i] = 0.0
                elif g_hi - g_lo <= 200.0:
                    g_max_node[u] = g_hi
                    node_uniform[u] = True
                    for m_i in range(width):
                        gm = g_cur[u, m_i]
                        sc = math.exp(gm - g_hi) if math.isfinite(gm) else 0.0
                        for j in range(width):
                            m_cur[u, j, m_i] *= sc
                else:
                    g_max_node[u] = g_hi
                    node_uniform[u] = False
            for ri in range(n_rep):
                u = node[ri]
                if node_uniform[u]:
                    g_add = g_max_node[u]
                    if not math.isfinite(g_add):
                        for j in range(width):
                            for i in range(width):
                                cur_all[ri, j, i] = 0.0
                        for i in range(width):
                            gauge_all[ri, i] = -np.inf
                        continue
                    for r_idx in range(width):
                        row_max[r_idx] = 0.0
                    for j in range(width):
                        for r_idx in range(width):
                            moved[j, r_idx] = 0.0
                        for m_i in range(width):
                            coeff = m_cur[u, j, m_i]
                            for r_idx in range(width):
                                moved[j, r_idx] += cur_all[ri, m_i, r_idx] * coeff
                        for r_idx in range(width):
                            val = moved[j, r_idx]
                            if val > row_max[r_idx]:
                                row_max[r_idx] = val
                    for r_idx in range(width):
                        top = row_max[r_idx]
                        if top == 0.0 or not math.isfinite(gauge_all[ri, r_idx]):
                            gauge_all[ri, r_idx] = -np.inf
                            for j in range(width):
                                cur_all[ri, j, r_idx] = 0.0
                        elif top < 1e-100 or top > 1e100 or final_step:
                            gauge_all[ri, r_idx] += g_add + math.log(top)
                            inv_top = 1.0 / top
                            for j in range(width):
                                cur_all[ri, j, r_idx] = moved[j, r_idx] * inv_top
                        else:
                            gauge_all[ri, r_idx] += g_add
                            for j in range(width):
                                cur_all[ri, j, r_idx] = moved[j, r_idx]
                else:
                    for r_idx in range(width):
                        if not math.isfinite(gauge_all[ri, r_idx]):
                            for j in range(width):
                                cur_all[ri, j, r_idx] = 0.0
                            continue
                        sh = -np.inf
                        for m_i in range(width):
                            if cur_all[ri, m_i, r_idx] > 0.0 and g_cur[u, m_i] > sh:
                                sh = g_cur[u, m_i]
                        if not math.isfinite(sh):
                            gauge_all[ri, r_idx] = -np.inf
                            for j in range(width):
                                cur_all[ri, j, r_idx] = 0.0
                            continue
                        for m_i in range(width):
                            c_val = cur_all[ri, m_i, r_idx]
                            gm = g_cur[u, m_i]
                            scaled_col[m_i] = c_val * math.exp(gm - sh) if (c_val > 0.0 and math.isfinite(gm)) else 0.0
                        top = 0.0
                        for j in range(width):
                            acc = 0.0
                            for m_i in range(width):
                                acc += scaled_col[m_i] * m_cur[u, j, m_i]
                            moved[j, r_idx] = acc
                            if acc > top:
                                top = acc
                        if top == 0.0:
                            gauge_all[ri, r_idx] = -np.inf
                            for j in range(width):
                                cur_all[ri, j, r_idx] = 0.0
                        elif top < 1e-100 or top > 1e100 or final_step:
                            gauge_all[ri, r_idx] += sh + math.log(top)
                            inv_top = 1.0 / top
                            for j in range(width):
                                cur_all[ri, j, r_idx] = moved[j, r_idx] * inv_top
                        else:
                            gauge_all[ri, r_idx] += sh
                            for j in range(width):
                                cur_all[ri, j, r_idx] = moved[j, r_idx]


@kernel(
    overloads=sigs(
        "i64, i64[1]*4, i64[2], f64[2], f64[4], b[1], f64[4], f64[2], i64[2], b[2], i64[1], f32[5], f64[3]"
    ),
    cache=True,
    nogil=True,
)
def _compile_bins_task(
    task, starts, stops, first, second, codes, alt, transition, bypass, factors,
    exponent, representative, swapped, swap_perm, matrices, scales,
):
    _, pairs, bins, width, _ = matrices.shape
    chunks = (bins + MATRIX_CHUNK_BINS - 1) // MATRIX_CHUNK_BINS
    s, chunk = task // chunks, task % chunks
    b_start = chunk * MATRIX_CHUNK_BINS
    b_stop = min(bins, (chunk + 1) * MATRIX_CHUNK_BINS)
    max_len = 0
    if not bypass[s]:
        for b in range(b_start, b_stop):
            blen = stops[b] - starts[b]
            if blen > max_len:
                max_len = blen
    seg_cap = max_len if max_len <= _BIN_TEMPER_MAX_SITES else np.int64(_BIN_TEMPER_MAX_SITES)
    obs_sites = np.empty(seg_cap + 1, dtype=np.int64) if seg_cap > 0 else np.empty(0, dtype=np.int64)
    t_comp = np.empty((seg_cap + 1, width, width)) if seg_cap > 0 else np.empty((0, 0, 0))
    t_buf = np.empty((width, width))
    bin_factors = (
        np.empty((seg_cap + 1, ALLELE_FACTOR_ROWS, width))
        if (seg_cap > 0 and codes.size)
        else np.empty((0, 0, 0))
    )
    current = np.empty((width, width))
    moved = np.empty_like(current)
    weighted = np.empty(width)
    row_max = np.empty(width)
    row_gauge = np.empty(width)
    rep_pairs = np.empty(pairs, dtype=np.int64)
    named = np.int64(len(alt) - 1)
    for b in range(b_start, b_stop):
        b0 = starts[b]
        b1 = stops[b]
        blen = b1 - b0
        w_bin = exponent[s, b]
        if bypass[s] or blen <= 0:
            for p in range(pairs):
                if bypass[s]:
                    matrices[s, p, b] = 0.0
                    matrices[s, p, b, 0, 0] = 1.0
                    scales[s, p, b] = 0.0
                else:
                    matrices[s, p, b] = 0.0
                    for c in range(width):
                        matrices[s, p, b, c, c] = 1.0
                    scales[s, p, b] = 0.0
            continue
        n_rep = np.int64(0)
        for p in range(pairs):
            r = representative[p, b] if representative.size else p
            if r == p:
                rep_pairs[n_rep] = p
                n_rep += 1
        n_steps, next_t = _precompose_bin_runs_seg(
            transition, factors, s, b0, b1, seg_cap, obs_sites, t_comp, t_buf
        )
        single_seg = next_t >= b1
        use_trie = codes.size > 0 and n_rep >= 12 and (n_steps >= 3 or not single_seg)
        if single_seg and not use_trie:
            use_cache = False
            if codes.size and w_bin != 1.0:
                for k in range(n_steps):
                    t = obs_sites[k]
                    if t >= 0:
                        for row in range(ALLELE_FACTOR_ROWS):
                            for c in range(width):
                                bin_factors[k, row, c] = factors[s, t, row, c] ** w_bin
                use_cache = True
            for p in range(pairs):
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
                repeated = x == y and x < named
                current[:, :] = 0.0
                for c in range(width):
                    current[c, c] = 1.0
                row_gauge[:] = 0.0
                for k in range(n_steps):
                    t = obs_sites[k]
                    has_em = t >= 0
                    if has_em:
                        table = p
                        if codes.size:
                            code = codes[t, x]
                            table = ALLELE_FACTOR_ROWS - 1 if repeated and code == 2 else 4 * code + codes[t, y]
                        if use_cache:
                            for j in range(width):
                                weighted[j] = bin_factors[k, table, j]
                        else:
                            factor = factors[s, t, table]
                            for j in range(width):
                                weighted[j] = factor[j] if w_bin == 1.0 else factor[j] ** w_bin
                    row_max[:] = 0.0
                    for j in range(width):
                        moved[j] = 0.0
                        for i in range(width):
                            coefficient = t_comp[k, i, j]
                            for r_idx in range(width):
                                moved[j, r_idx] += current[i, r_idx] * coefficient
                        if has_em:
                            wj = weighted[j]
                            for r_idx in range(width):
                                value = moved[j, r_idx] * wj
                                moved[j, r_idx] = value
                                row_max[r_idx] = max(row_max[r_idx], value)
                        else:
                            for r_idx in range(width):
                                value = moved[j, r_idx]
                                row_max[r_idx] = max(row_max[r_idx], value)
                    current, moved = moved, current
                    for i in range(width):
                        top = row_max[i]
                        if top == 0.0:
                            row_gauge[i] = -np.inf
                        elif top < 1e-100 or top > 1e100 or k + 1 == n_steps:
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
        else:
            # Either trie-accelerated (large n_rep, F108) or multi-segment (> _BIN_TEMPER_MAX_SITES obs sites, F109).
            cur_all = np.zeros((n_rep, width, width), dtype=np.float64)
            for ri in range(n_rep):
                for c in range(width):
                    cur_all[ri, c, c] = 1.0
            gauge_all = np.zeros((n_rep, width), dtype=np.float64)
            is_first_seg = True
            seg_n = n_steps
            seg_next = next_t
            while True:
                is_last_seg = seg_next >= b1
                use_cache = False
                if codes.size and w_bin != 1.0:
                    for k in range(seg_n):
                        t = obs_sites[k]
                        if t >= 0:
                            for row in range(ALLELE_FACTOR_ROWS):
                                for c in range(width):
                                    bin_factors[k, row, c] = factors[s, t, row, c] ** w_bin
                    use_cache = True
                if codes.size > 0 and n_rep >= 12 and seg_n >= 3:
                    _apply_segment_trie(
                        seg_n, obs_sites, t_comp, factors, s, bin_factors, use_cache, w_bin,
                        codes, first, second, named, rep_pairs, n_rep, width,
                        cur_all, gauge_all, is_first_seg, is_last_seg,
                    )
                else:
                    for ri in range(n_rep):
                        p = rep_pairs[ri]
                        x, y = first[p], second[p]
                        repeated = x == y and x < named
                        for j in range(width):
                            for i in range(width):
                                current[j, i] = cur_all[ri, j, i]
                        for i in range(width):
                            row_gauge[i] = gauge_all[ri, i]
                        for k in range(seg_n):
                            t = obs_sites[k]
                            has_em = t >= 0
                            if has_em:
                                table = p
                                if codes.size:
                                    code = codes[t, x]
                                    table = ALLELE_FACTOR_ROWS - 1 if repeated and code == 2 else 4 * code + codes[t, y]
                                if use_cache:
                                    for j in range(width):
                                        weighted[j] = bin_factors[k, table, j]
                                else:
                                    factor = factors[s, t, table]
                                    for j in range(width):
                                        weighted[j] = factor[j] if w_bin == 1.0 else factor[j] ** w_bin
                            row_max[:] = 0.0
                            for j in range(width):
                                moved[j] = 0.0
                                for i in range(width):
                                    coefficient = t_comp[k, i, j]
                                    for r_idx in range(width):
                                        moved[j, r_idx] += current[i, r_idx] * coefficient
                                if has_em:
                                    wj = weighted[j]
                                    for r_idx in range(width):
                                        value = moved[j, r_idx] * wj
                                        moved[j, r_idx] = value
                                        row_max[r_idx] = max(row_max[r_idx], value)
                                else:
                                    for r_idx in range(width):
                                        value = moved[j, r_idx]
                                        row_max[r_idx] = max(row_max[r_idx], value)
                            current, moved = moved, current
                            for i in range(width):
                                top = row_max[i]
                                if top == 0.0:
                                    row_gauge[i] = -np.inf
                                elif top < 1e-100 or top > 1e100 or (is_last_seg and k + 1 == seg_n):
                                    row_gauge[i] += math.log(top)
                                    for j in range(width):
                                        current[j, i] /= top
                        for j in range(width):
                            for i in range(width):
                                cur_all[ri, j, i] = current[j, i]
                        for i in range(width):
                            gauge_all[ri, i] = row_gauge[i]
                is_first_seg = False
                if is_last_seg:
                    break
                seg_n, seg_next = _precompose_bin_runs_seg(
                    transition, factors, s, seg_next, b1, seg_cap, obs_sites, t_comp, t_buf
                )
            ri = np.int64(0)
            for p in range(pairs):
                r = representative[p, b] if representative.size else p
                if r == p:
                    gauge = -np.inf
                    for i in range(width):
                        if gauge_all[ri, i] > gauge:
                            gauge = gauge_all[ri, i]
                    if not math.isfinite(gauge):
                        gauge = 0.0
                    for i in range(width):
                        gi = gauge_all[ri, i]
                        scale = math.exp(gi - gauge) if math.isfinite(gi) else 0.0
                        for j in range(width):
                            matrices[s, p, b, i, j] = cur_all[ri, j, i] * scale
                    scales[s, p, b] = gauge
                    ri += 1
                else:
                    if swapped[p, b]:
                        for i in range(width):
                            pi = swap_perm[i]
                            for j in range(width):
                                matrices[s, p, b, i, j] = matrices[s, r, b, pi, swap_perm[j]]
                    else:
                        matrices[s, p, b] = matrices[s, r, b]
                    scales[s, p, b] = scales[s, r, b]

@kernel(overloads=sigs("TAPE, f64[2], i64[2], b[2], i64[1], f32[5], f64[3]", TAPE=_TAPE),
        cache=True, parallel=True, nogil=True)
def _compile_bins(tape, exponent, representative, swapped, swap_perm, matrices, scales):
    """Multiply the basis rows together, pre-composing unobserved site runs and tempering per bin."""
    starts, stops, first, second, codes, alt, transition, _, bypass, factors = tape
    samples, _, bins, _, _ = matrices.shape
    chunks = (bins + MATRIX_CHUNK_BINS - 1) // MATRIX_CHUNK_BINS
    for task in prange(samples * chunks):
        _compile_bins_task(
            np.int64(task), starts, stops, first, second, codes, alt, transition, bypass, factors,
            exponent, representative, swapped, swap_perm, matrices, scales,
        )


@kernel(overloads="f64[4], f64[3], f64[2], f64[1], f64[4], f64[3]", cache=True, parallel=True, nogil=True)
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
              allele_misread=0.0, chain=None, miss=None, homozygote_factor=0.0, *,
              het_q=None, het_inv=0.0, apply_gamma=None, is_override=None, gamma_weight=None):
    """Build reusable site tables and the entry law: (tape, float64[n, C]). ``chain``: the class operators and laws
    with the foreign class (foreign_chain) of a builder with a foreign share; the chain then has one class more than
    ``parts``, whose site factor is the foreign read's count ratio. ``miss``: the sites' allele-loss rates (None: 0),
    with ``gl`` already through the channel (science.shared.observation). Optional ``het_q``, ``het_inv``,
    ``apply_gamma``, ``is_override`` apply read_model heterozygote anchoring gamma(s, t) on eligible rows
    before miss_class_ratios."""
    return _make_tape(parts, observed, alt, gl, cohort, epsilon, starts, stops, counts, error, loss, depth, bypass,
                      allele_misread, chain, miss, homozygote_factor,
                      het_q=het_q, het_inv=het_inv, apply_gamma=apply_gamma, is_override=is_override,
                      gamma_weight=gamma_weight)


def _compact_codes(alt: np.ndarray) -> np.ndarray:
    """int64[sites, S] compact allele codes (ALLELE_FACTOR_ROWS): named alleles 0 / 1 / 2 (fractional), BACKGROUND's
    0 / 1 / 3; or an empty array, meaning one factor row per label pair, when some site's fractional named alleles do
    not share one value. The panel fills every uncalled named allele of a site with the same frequency, so production
    tapes are compact; BACKGROUND's own law (the cohort's) is the fourth code."""
    alt = np.ascontiguousarray(alt, dtype=np.float64)
    codes = np.empty((alt.shape[1], alt.shape[0]), dtype=np.int64)
    mismatched = np.empty(alt.shape[1], dtype=np.bool_)
    with bounded_team(-(-alt.shape[1] // CODE_BLOCK_SITES)):
        _code_sites(ro_view(alt), codes, mismatched)
    if len(alt) > 1 and mismatched.any():
        return np.empty((0, 0), dtype=np.int64)
    return codes


# Sites per work item of the parallel allele coding (dimension-only scheduling: no effect on any value).
CODE_BLOCK_SITES = 4096


@kernel(overloads="f64[2]:ro, i64[2], b[1]", cache=True, parallel=True, nogil=True)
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
               allele_misread=0.0, chain=None, miss=None, homozygote_factor=0.0, *,
               het_q=None, het_inv=0.0, apply_gamma=None, is_override=None, gamma_weight=None):
    transition, law, class_lik = parts
    transition = np.require(transition, dtype=np.float64, requirements=("C", "W"))
    law = np.require(law, dtype=np.float64, requirements=("C", "W"))
    class_lik = np.require(class_lik, dtype=np.float64, requirements=("C", "W"))
    alt = np.require(alt, dtype=np.float64, requirements=("C", "W"))
    first, second = np.triu_indices(len(alt))
    codes = _compact_codes(alt)
    # the tape keeps neither array and its kernels only read them: a copy only where layout, type or writability differ
    observed = np.require(observed, dtype=np.bool_, requirements=("C", "W"))
    gl = np.require(gl, dtype=np.float64, requirements=("C", "W"))
    counts = np.require(counts, dtype=np.float64, requirements=("C", "W"))
    error = np.require(error, dtype=np.float64, requirements=("C", "W"))
    loss = np.require(loss, dtype=np.float64, requirements=("C", "W"))
    bypass = np.require(bypass, dtype=np.bool_, requirements=("C", "W"))
    foreign = chain is not None
    width = law.shape[2] + (1 if foreign else 0)
    raw = np.empty((len(observed), observed.shape[1], ALLELE_FACTOR_ROWS if codes.size else len(first), width))
    miss = (
        np.zeros(observed.shape[1], dtype=np.float64)
        if miss is None
        else np.require(miss, dtype=np.float64, requirements=("C", "W"))
    )
    if apply_gamma is not None and bool(np.any(apply_gamma)) and counts.size > 0:
        gamma_site = het_gamma_table(counts, observed, het_q, het_inv, apply_gamma, is_override,
                                     gamma_weight=gamma_weight)
    else:
        gamma_site = np.empty((0, 0), dtype=np.float64)
    _site_factors(class_lik, law, observed, alt, gl, np.require(cohort, dtype=np.float64, requirements=("C", "W")),
                  float(epsilon), codes, first, second, counts, error, loss, bypass, raw, float(allele_misread),
                  miss, float(homozygote_factor), gamma_site)
    entry = max(0, int(starts[0]) - 1) if len(starts) else 0
    if law.shape[0] > 0:
        own_law = law[entry].copy()
    else:
        own_law = np.zeros((len(observed), law.shape[2]), dtype=np.float64)
        own_law[:, 0] = 1.0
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
        if law.shape[0] > 0:
            initial = law[entry].copy()
        else:
            initial = np.zeros((len(observed), width), dtype=np.float64)
            initial[:, 0] = 1.0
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


def _law_boundaries(tape, initial):
    """(law_entry, law_exit) float64[N, B, W] class laws at each bin's entry (starts[b]-1) and exit (stops[b]-1)."""
    starts, stops = tape[0], tape[1]
    law = tape[7]
    bypass = tape[8]
    samples, width = initial.shape
    n_bins = len(starts)
    law_entry = np.empty((samples, n_bins, width), dtype=np.float64)
    law_exit = np.empty((samples, n_bins, width), dtype=np.float64)
    if samples == 0 or n_bins == 0:
        return law_entry, law_exit
    if law.shape[0] == 0:
        law_entry[:] = initial[:, None, :]
        law_exit[:] = initial[:, None, :]
        return law_entry, law_exit
    entry_idx = np.maximum(0, starts - 1)
    exit_idx = np.where(stops > starts, stops - 1, entry_idx)
    law_entry[:, 0, :] = initial
    if n_bins > 1:
        law_entry[:, 1:, :] = np.swapaxes(law[entry_idx[1:]], 0, 1)
    law_exit[:, :, :] = np.swapaxes(law[exit_idx], 0, 1)
    if bool(np.any(bypass)):
        law_entry[bypass] = initial[bypass, None, :]
        law_exit[bypass] = initial[bypass, None, :]
    return (
        np.ascontiguousarray(law_entry, dtype=np.float64),
        np.ascontiguousarray(law_exit, dtype=np.float64),
    )


def _correction_rows(tape, initial, representative, swapped, swap_perm, shared):
    """Untempered D5P forward/backward rows and bin boundary laws depend only on the common tape."""
    if shared is not None and "rows" in shared:
        return shared["rows"]
    shape = (len(initial), len(tape[2]), len(tape[0]))
    width = initial.shape[1]
    rows = np.empty((*shape, width))
    logs = np.empty(shape)
    cols = np.empty((*shape, width))
    col_logs = np.empty(shape)
    law_entry, law_exit = _law_boundaries(tape, initial)
    _untempered_rows(tape, representative, swapped, swap_perm, rows, logs)
    _untempered_cols(tape, law_entry, representative, swapped, swap_perm, cols, col_logs)
    result = rows, logs, cols, col_logs, law_entry, law_exit
    if shared is not None:
        shared["rows"] = result
    return result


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
    n_bins = len(tape[0])
    if weight.shape != (len(initial), n_bins):
        raise ValueError(f"weight must have per-bin shape ({len(initial)}, {n_bins}), got {weight.shape}")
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
    shape = (len(initial), len(tape[2]), n_bins)
    matrices = np.empty((*shape, width, width), dtype=np.float32)
    scale = np.empty(shape)
    _compile_bins(tape, weight, representative, swapped, perm, matrices, scale)
    if np.any(weight != 1.0):
        rows, logs, cols, col_logs, law_entry, law_exit = _correction_rows(
            tape, initial, representative, swapped, perm, shared,
        )
        carry_correction(matrices, weight, initial, rows, logs, cols, col_logs, law_entry, law_exit, scale)
    if bins is not None:
        matrices = np.ascontiguousarray(matrices[:, :, bins])
        scale = np.ascontiguousarray(scale[:, :, bins])
    return matrices, scale


@kernel(
    overloads=sigs(
        "f64[4], f64[3], b[2], f64[3], f64[1], f64[2], b[1], f64[3], f64[1], f64*2, f64[2], f64[4], f64[3]*2, i64[1], f64[3]"
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _build_site_tables_coherent(
    class_lik, law_own, seen, counts, error, loss_site, bypass, gl, miss, hom_factor, allele_misread,
    gamma_site, kappa_own, r_ref, r_alt, donor_slots, donor_ratios,
):
    """Precompute per-(sample, site) own count ratios kappa_own[N, L, 4, C] and donor ratios r_ref[N, L, 4],
    r_alt[N, L, 4] using per-site conditional depth-HMM loss loss_site[N, L], optional read_model heterozygote
    anchoring gamma_site[N, L], and miss_class_ratios."""
    samples, sites, _, n_own = kappa_own.shape
    has_gamma = gamma_site.size > 0
    for s in prange(samples):
        if bypass[s]:
            for t in range(sites):
                for cfg in range(4):
                    for c in range(n_own):
                        kappa_own[s, t, cfg, c] = 1.0
                    r_ref[s, t, cfg] = 1.0
                    r_alt[s, t, cfg] = 1.0
            continue
        e = error[s]
        tmp = np.empty((4, n_own + 2), dtype=np.float64)
        for t in range(sites):
            if not seen[s, t]:
                for cfg in range(4):
                    for c in range(n_own):
                        kappa_own[s, t, cfg, c] = 1.0
                    r_ref[s, t, cfg] = 1.0
                    r_alt[s, t, cfg] = 1.0
                continue
            ref_f = counts[s, t, 0]
            alt_f = counts[s, t, 1]
            dp = ref_f + alt_f
            g1 = gl[s, t, 1]
            for cfg in range(4):
                mean = 0.0
                for c in range(n_own):
                    mean += law_own[t, s, c] * class_lik[s, t, cfg, c]
                for c in range(n_own):
                    kappa_own[s, t, cfg, c] = class_lik[s, t, cfg, c] / mean if mean > 0.0 else 1.0
            ls = loss_site[s, t]
            for cfg in range(4):
                exp_p = e if cfg == 0 else (1.0 - e if cfg == 3 else 0.5)
                r_ref[s, t, cfg] = donor_ratio(np.int64(cfg), np.int64(0), alt_f, dp, e, ls, exp_p, allele_misread)
                r_alt[s, t, cfg] = donor_ratio(np.int64(cfg), np.int64(1), alt_f, dp, e, ls, exp_p, allele_misread)
            # At a converted or misfit site the ordinary error rate
            # alone is no longer the denominator of the count ratio.
            # Replacing by the same allele leaves every class unchanged.
            # Mix the opposite-donor ratio over misreading and read loss
            # before splitting the recipient's missed-allele branches.
            slot = donor_slots[t] if len(donor_slots) else -1
            if slot >= 0 and dp > 0.0:
                ref_delta = (1.0 - ls) * (donor_ratios[s, slot, 0] - 1.0)
                alt_delta = (1.0 - ls) * (donor_ratios[s, slot, 1] - 1.0)
                r_ref[s, t, 0] = 1.0 + allele_misread * ref_delta
                r_alt[s, t, 0] = 1.0 + (1.0 - allele_misread) * ref_delta
                r_ref[s, t, 3] = 1.0 + (1.0 - allele_misread) * alt_delta
                r_alt[s, t, 3] = 1.0 + allele_misread * alt_delta
            if has_gamma:
                gamma = gamma_site[s, t]
                if gamma != 1.0 and g1 > 0.0:
                    max_k = 0.0
                    for cfg in range(1, 3):
                        for c in range(n_own):
                            if kappa_own[s, t, cfg, c] > max_k:
                                max_k = kappa_own[s, t, cfg, c]
                        if r_ref[s, t, cfg] > max_k:
                            max_k = r_ref[s, t, cfg]
                        if r_alt[s, t, cfg] > max_k:
                            max_k = r_alt[s, t, cfg]
                    cap = (_MAX_SITE_FACTOR_HET / g1) if g1 > _GAMMA_G1_SWITCH else _MAX_GAMMA_KAPPA
                    g_eff = gamma
                    if max_k > 0.0 and ((max_k > 1.0 and gamma > cap / max_k) or (max_k <= 1.0 and max_k * gamma > cap)):
                        g_eff = cap / max_k
                    for cfg in range(1, 3):
                        for c in range(n_own):
                            kappa_own[s, t, cfg, c] *= g_eff
                        r_ref[s, t, cfg] *= g_eff
                        r_alt[s, t, cfg] *= g_eff
            if miss[t] != 0.0:
                for cfg in range(4):
                    for c in range(n_own):
                        tmp[cfg, c] = kappa_own[s, t, cfg, c]
                    tmp[cfg, n_own] = r_ref[s, t, cfg]
                    tmp[cfg, n_own + 1] = r_alt[s, t, cfg]
                miss_class_ratios(tmp, gl[s, t, 0], gl[s, t, 1], gl[s, t, 2], miss[t], hom_factor)
                for cfg in range(4):
                    for c in range(n_own):
                        kappa_own[s, t, cfg, c] = tmp[cfg, c]
                    r_ref[s, t, cfg] = tmp[cfg, n_own]
                    r_alt[s, t, cfg] = tmp[cfg, n_own + 1]


@kernel(overloads="i64[1]*2, b[2], b[1], i64[1]*2", cache=True, parallel=True, nogil=True)
def _plan_coherent_runs(starts, stops, seen, bypass, sched_counts, run_counts):
    """Count compressed schedule entries and multi-site unobserved runs per sample for _compile_coherent_bins."""
    samples = seen.shape[0]
    n_bins = len(starts)
    for s in prange(samples):
        if bypass[s]:
            sched_counts[s] = 0
            run_counts[s] = 0
            continue
        sc = np.int64(0)
        rc = np.int64(0)
        for b in range(n_bins):
            b0 = starts[b]
            b1 = stops[b]
            pending = np.int64(0)
            for t in range(b0, b1):
                if seen[s, t]:
                    sc += 1
                    if pending > 0:
                        rc += 1
                    pending = np.int64(0)
                else:
                    pending += 1
            if pending > 0:
                sc += 1
                rc += 1
        sched_counts[s] = sc
        run_counts[s] = rc


@kernel(
    overloads=sigs(
        "i64, i64[1]*2, b[2], b[1], f64[4]*2, f64[2], f64[1], i64[1]*2, i64[2]*2,"
        " i64[1]*2, f64[3], f64[2], b, f64[3], f64[2], f64[3]"
    ),
    cache=True,
    nogil=True,
)
def _fill_coherent_runs_sample(
    s, starts, stops, seen, bypass, trans_own, chain_trans, survival, foreign_depth,
    sched_offsets, run_offsets, bin_k0, bin_k1, sched_site, sched_run,
    run_chain, run_for, need_fown, run_fa, run_fv, run_ff,
):
    n_bins = len(starts)
    W = chain_trans.shape[2]
    C = W - 1
    if bypass[s]:
        for b in range(n_bins):
            bin_k0[s, b] = 0
            bin_k1[s, b] = 0
        return
    m = foreign_depth[s]
    p0 = math.exp(-m)
    p1 = -math.expm1(-m)
    has_for = m > 0.0
    do_fown = need_fown and has_for
    k_pos = sched_offsets[s]
    r_pos = run_offsets[s]

    c_mat = np.empty((W, W), dtype=np.float64)
    c_tmp = np.empty((W, W), dtype=np.float64)
    fa = np.empty((C, C), dtype=np.float64)
    fv = np.empty(C, dtype=np.float64)
    ff = np.empty((C, C), dtype=np.float64)
    f_tmp = np.empty((C, C), dtype=np.float64)
    fv_tmp = np.empty(C, dtype=np.float64)
    ff_tmp = np.empty((C, C), dtype=np.float64)

    for b in range(n_bins):
        bin_k0[s, b] = k_pos
        b0 = starts[b]
        b1 = stops[b]
        t = b0
        while t < b1:
            if seen[s, t]:
                # Single observed site with no preceding unobserved sites: direct path (zero run storage).
                sched_site[k_pos] = t
                sched_run[k_pos] = -1
                k_pos += 1
                t += 1
                continue
            # Run of >= 1 unobserved sites starting at t, ending at either the next observed site or b1 - 1.
            run_start = t
            while t < b1 and not seen[s, t]:
                t += 1
            if t < b1:
                run_end = t + 1
                end_site = t
                t += 1
            else:
                run_end = b1
                end_site = -1

            for i in range(W):
                for j in range(W):
                    c_mat[i, j] = 1.0 if i == j else 0.0
            if do_fown:
                for i in range(C):
                    fv[i] = 0.0
                    for j in range(C):
                        fa[i, j] = 0.0
                        ff[i, j] = 1.0 if i == j else 0.0
            alpha_surv = 1.0
            beta_own = 0.0
            beta_for = 0.0
            s_oo = 1.0
            s_of = 0.0
            s_fo = 0.0
            s_ff = 1.0

            for u in range(run_start, run_end):
                phi = survival[s, u]
                q = math.exp(-m * (1.0 - phi))
                p01 = -math.expm1(-m * (1.0 - phi))
                leave = p0 * (p01 / p1) if has_for else 1.0 - phi
                if has_for:
                    p_surv = -math.expm1(-m * phi) / p1
                    p_fresh = (1.0 - leave) - p_surv
                    if p_fresh < 0.0:
                        p_fresh = 0.0
                    alpha_surv = p_surv * alpha_surv
                    beta_own = p_surv * beta_own + p01 * s_oo + p_fresh * s_fo
                    beta_for = p_surv * beta_for + p01 * s_of + p_fresh * s_ff
                    ns_oo = q * s_oo + leave * s_fo
                    ns_of = q * s_of + leave * s_ff
                    ns_fo = p01 * s_oo + (1.0 - leave) * s_fo
                    ns_ff = p01 * s_of + (1.0 - leave) * s_ff
                    s_oo, s_of, s_fo, s_ff = ns_oo, ns_of, ns_fo, ns_ff
                else:
                    alpha_surv = 0.0
                    beta_own = 0.0
                    beta_for = 0.0

                if do_fown:
                    om_lv = 1.0 - leave
                    for i in range(C):
                        for j in range(C):
                            acc_a = 0.0
                            acc_f = 0.0
                            for h in range(C):
                                t_hj = trans_own[u, s, h, j]
                                acc_a += (p01 * c_mat[i, h] + om_lv * fa[i, h]) * t_hj
                                acc_f += (om_lv * ff[i, h]) * t_hj
                            f_tmp[i, j] = acc_a
                            ff_tmp[i, j] = acc_f
                    for j in range(C):
                        acc_v = 0.0
                        for h in range(C):
                            acc_v += (p01 * c_mat[C, h] + om_lv * fv[h]) * trans_own[u, s, h, j]
                        fv_tmp[j] = acc_v
                    for i in range(C):
                        fv[i] = fv_tmp[i]
                        for j in range(C):
                            fa[i, j] = f_tmp[i, j]
                            ff[i, j] = ff_tmp[i, j]

                for i in range(W):
                    for j in range(W):
                        acc = 0.0
                        for h in range(W):
                            acc += c_mat[i, h] * chain_trans[u, s, h, j]
                        c_tmp[i, j] = acc
                for i in range(W):
                    for j in range(W):
                        c_mat[i, j] = c_tmp[i, j]

            for i in range(W):
                for j in range(W):
                    run_chain[r_pos, i, j] = c_mat[i, j]
            run_for[r_pos, 0] = alpha_surv
            run_for[r_pos, 1] = beta_own
            run_for[r_pos, 2] = beta_for
            if do_fown:
                for i in range(C):
                    run_fv[r_pos, i] = fv[i]
                    for j in range(C):
                        run_fa[r_pos, i, j] = fa[i, j]
                        run_ff[r_pos, i, j] = ff[i, j]
            sched_site[k_pos] = end_site
            sched_run[k_pos] = r_pos
            k_pos += 1
            r_pos += 1
        bin_k1[s, b] = k_pos

@kernel(
    overloads=sigs(
        "i64[1]*2, b[2], b[1], f64[4], f64[3], f64[4], f64[2], f64[1], i64[1]*2, i64[2]*2,"
        " i64[1]*2, f64[3], f64[2], b, f64[3], f64[2], f64[3]"
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _fill_coherent_runs(
    starts, stops, seen, bypass, trans_own, law_own, chain_trans, survival, foreign_depth,
    sched_offsets, run_offsets, bin_k0, bin_k1, sched_site, sched_run,
    run_chain, run_for, need_fown, run_fa, run_fv, run_ff,
):
    """Pre-compose runs of unobserved site transitions once per (sample, bin) for _compile_coherent_bins."""
    samples = seen.shape[0]
    for s in prange(samples):
        _fill_coherent_runs_sample(
            np.int64(s), starts, stops, seen, bypass, trans_own, chain_trans, survival, foreign_depth,
            sched_offsets, run_offsets, bin_k0, bin_k1, sched_site, sched_run,
            run_chain, run_for, need_fown, run_fa, run_fv, run_ff,
        )


@kernel(
    overloads=sigs(
        "i64, i64[1]*3, f64[2], f64[4], f64[3], f64[4]*2, f64[3]*2, f64[2], f64[3], f64[2], f64[1],"
        " f64*2, f64[2], f64[1], b[1], f64[2]*2, f64[1], i64[2]*2, i64[1]*2, f64[3], f64[2],"
        " f64[3], f64[2], f64[3], f32[5], f64[3], b, f64[2], f32[5], f64[3], b, i64*2, i64[1]*2"
    ),
    cache=True,
    nogil=True,
)
def _compile_coherent_bins_task(
    task, stops, first, second, alt, transition_own, law_own, chain_trans,
    kappa_own, r_ref, r_alt, loss_site, gl, cohort, miss, epsilon, allele_misread,
    survival, foreign_depth, bypass, initial, weight, pi_d,
    bin_k0, bin_k1, sched_site, sched_run, run_chain, run_for, run_fa, run_fv, run_ff,
    matrices, scales, has_second, weight2, matrices2, scales2, foreign_het_shift,
    entry_t, max_klen, shift_h2, shift_h1,
):
    _, pairs, n_bins, W, _ = matrices.shape
    C = W - 1
    D = len(pi_d)
    named = alt.shape[0] - 1
    s = np.int64(task // pairs)
    p = np.int64(task % pairs)

    if bypass[s]:
        for b_idx in range(n_bins):
            matrices[s, p, b_idx] = 0.0
            matrices[s, p, b_idx, 0, 0] = 1.0
            scales[s, p, b_idx] = 0.0
            if has_second:
                matrices2[s, p, b_idx] = 0.0
                matrices2[s, p, b_idx, 0, 0] = 1.0
                scales2[s, p, b_idx] = 0.0
        return

    bin_R = np.empty((max_klen, W), dtype=np.float64)
    current = np.empty((W, W), dtype=np.float64)
    moved_m = np.empty((W, W), dtype=np.float64)
    weighted = np.empty(W, dtype=np.float64)
    row_max = np.empty(W, dtype=np.float64)
    row_gauge = np.empty(W, dtype=np.float64)
    a_own = np.empty(C, dtype=np.float64)
    new_own = np.empty(C, dtype=np.float64)
    own_tr = np.empty(C, dtype=np.float64)
    q_own = np.empty(C, dtype=np.float64)
    new_q_own = np.empty(C, dtype=np.float64)
    het_ref_c = np.empty(C, dtype=np.float64)
    het_alt_c = np.empty(C, dtype=np.float64)
    a_for = np.empty(D, dtype=np.float64)
    law_w1 = np.empty(W, dtype=np.float64)
    law_w2 = np.empty(W, dtype=np.float64)
    mv_v = np.empty(W, dtype=np.float64)
    work_v = np.empty((4, W), dtype=np.float64)
    id_perm = np.arange(W, dtype=np.int64)

    m = foreign_depth[s]
    p0 = math.exp(-m)
    p1 = -math.expm1(-m)
    has_for = m > 0.0

    x = first[p]
    y = second[p]
    same = (x == y) and (x < named)

    for c in range(C):
        a_own[c] = p0 * law_own[entry_t, s, c]
        q_own[c] = law_own[entry_t, s, c]
    for d in range(D):
        a_for[d] = p1 * pi_d[d]
    for c in range(W):
        law_w1[c] = initial[s, c]
        law_w2[c] = initial[s, c]

    # F1: precompute component-wide tempering flags so law_w1/law_w2 propagate across w == 1.0 bins.
    any_temper1 = False
    for b_i in range(n_bins):
        if weight[s, b_i] != 1.0:
            any_temper1 = True
            break
    any_temper2 = False
    if has_second:
        for b_i in range(n_bins):
            if weight2[s, b_i] != 1.0:
                any_temper2 = True
                break

    for b_idx in range(n_bins):
        b = np.int64(b_idx)
        k0 = int(bin_k0[s, b])
        k1 = int(bin_k1[s, b])
        klen = k1 - k0
        ll_untemp = 0.0

        # Pass 1: untempered (C + D) coherent foreign forward sweep over bin b's compressed schedule
        for k_off in range(klen):
            k = k0 + k_off
            t = int(sched_site[k])
            r_idx_run = int(sched_run[k])

            sum_own = 0.0
            for i in range(C):
                sum_own += a_own[i]
            sum_for = 0.0
            for d in range(D):
                sum_for += a_for[d]

            if r_idx_run >= 0:
                for j in range(C):
                    acc = sum_for * run_chain[r_idx_run, C, j]
                    for i in range(C):
                        acc += a_own[i] * run_chain[r_idx_run, i, j]
                    new_own[j] = acc
                if has_for:
                    a_s = run_for[r_idx_run, 0]
                    fresh_mass = run_for[r_idx_run, 1] * sum_own + run_for[r_idx_run, 2] * sum_for
                    prior_for_tot = 0.0
                    for d in range(D):
                        val = a_s * a_for[d] + fresh_mass * pi_d[d]
                        a_for[d] = val
                        prior_for_tot += val
                    if foreign_het_shift:
                        if prior_for_tot > 0.0:
                            inv_tf = 1.0 / prior_for_tot
                            for j in range(C):
                                acc_q = sum_for * run_fv[r_idx_run, j]
                                for i in range(C):
                                    acc_q += (
                                        a_own[i] * run_fa[r_idx_run, i, j]
                                        + (sum_for * q_own[i]) * run_ff[r_idx_run, i, j]
                                    )
                                new_q_own[j] = acc_q * inv_tf
                        else:
                            last_t = t if t >= 0 else int(stops[b]) - 1
                            for j in range(C):
                                new_q_own[j] = law_own[last_t, s, j]
                        for j in range(C):
                            q_own[j] = new_q_own[j]
                else:
                    prior_for_tot = 0.0
                    for d in range(D):
                        a_for[d] = 0.0
                for j in range(C):
                    a_own[j] = new_own[j]
            else:
                phi = survival[s, t]
                q = math.exp(-m * (1.0 - phi))
                p01 = -math.expm1(-m * (1.0 - phi))
                leave = p0 * (p01 / p1) if has_for else 1.0 - phi
                if has_for:
                    p_surv = -math.expm1(-m * phi) / p1
                    p_fresh = (1.0 - leave) - p_surv
                    if p_fresh < 0.0:
                        p_fresh = 0.0
                else:
                    p_surv = 0.0
                    p_fresh = 1.0 - leave

                for j in range(C):
                    acc = 0.0
                    for i in range(C):
                        acc += a_own[i] * transition_own[t, s, i, j]
                    own_tr[j] = acc
                    new_own[j] = q * acc + leave * sum_for * law_own[t, s, j]

                if has_for and foreign_het_shift:
                    stay_f = (1.0 - leave) * sum_for
                    tot_f = p01 * sum_own + stay_f
                    if tot_f > 0.0:
                        inv_tf = 1.0 / tot_f
                        for j in range(C):
                            acc_q = 0.0
                            for i in range(C):
                                acc_q += q_own[i] * transition_own[t, s, i, j]
                            new_q_own[j] = (p01 * own_tr[j] + stay_f * acc_q) * inv_tf
                    else:
                        for j in range(C):
                            new_q_own[j] = law_own[t, s, j]
                    for j in range(C):
                        q_own[j] = new_q_own[j]
                for j in range(C):
                    a_own[j] = new_own[j]

                fresh_mass = p01 * sum_own + p_fresh * sum_for
                prior_for_tot = 0.0
                for d in range(D):
                    val = p_surv * a_for[d] + fresh_mass * pi_d[d]
                    a_for[d] = val
                    prior_for_tot += val

            if t < 0:
                for c in range(W):
                    bin_R[k_off, c] = 1.0
                continue

            g0 = gl[s, t, 0]
            g1 = gl[s, t, 1]
            g2 = gl[s, t, 2]
            bg = cohort[s, t]
            w00, w01, w10, w11 = configuration_weights(alt[x, t], alt[y, t], bool(same))
            w00, w01, w10, w11 = misread_ordered(w00, w01, w10, w11, allele_misread)

            p_pair = w00 * g0 + (w01 + w10) * g1 + w11 * g2
            mixed = (1.0 - epsilon) * p_pair + epsilon * bg
            if mixed <= 0.0:
                for c in range(C):
                    bin_R[k_off, c] = 1.0
                bin_R[k_off, C] = 1.0 if has_for else 0.0
                continue

            for c in range(C):
                num = (
                    w00 * g0 * kappa_own[s, t, 0, c]
                    + (w01 * kappa_own[s, t, 1, c] + w10 * kappa_own[s, t, 2, c]) * g1
                    + w11 * g2 * kappa_own[s, t, 3, c]
                )
                rc = ((1.0 - epsilon) * num + epsilon * bg) / mixed
                bin_R[k_off, c] = rc
                a_own[c] *= rc

            if not has_for:
                bin_R[k_off, C] = 0.0
            elif foreign_het_shift and prior_for_tot > 0.0:
                inv_mix = 1.0 / mixed
                om_e = 1.0 - epsilon
                c_bg = (epsilon * bg) * inv_mix
                hom_ref = om_e * (w00 * g0 * r_ref[s, t, 0] + w11 * g2 * r_ref[s, t, 3]) * inv_mix
                hom_alt = om_e * (w00 * g0 * r_alt[s, t, 0] + w11 * g2 * r_alt[s, t, 3]) * inv_mix
                # F2: decompose heterozygous foreign emission on allele-loss sites into unmissed shifted
                # branch (1 - het_w) plus missed survivor homozygote branch (het_w * r_ref/r_alt[survivor]).
                ms = miss[t]
                het_w = 0.0
                survivor = np.int64(0)
                if ms != 0.0 and g1 > 0.0:
                    if ms > 0.0:
                        survivor = np.int64(0)
                        het_w = min(1.0, ms * g0 / g1)
                    else:
                        survivor = np.int64(3)
                        het_w = min(1.0, (-ms) * g2 / g1)
                    het_miss_w = het_w * om_e * (w01 + w10) * g1 * inv_mix
                    hom_ref += het_miss_w * r_ref[s, t, survivor]
                    hom_alt += het_miss_w * r_alt[s, t, survivor]
                ls = loss_site[s, t]
                om_ls = 1.0 - ls
                het_ref_bar = 0.0
                het_alt_bar = 0.0
                for c in range(C):
                    s1 = shift_h1[c]
                    s2 = shift_h2[c]
                    if het_w != 0.0:
                        ks_c = het_w * kappa_own[s, t, survivor, c]
                        ks_s1 = het_w * kappa_own[s, t, survivor, s1]
                        ks_s2 = het_w * kappa_own[s, t, survivor, s2]
                        k1c = max(0.0, kappa_own[s, t, 1, c] - ks_c)
                        k2c = max(0.0, kappa_own[s, t, 2, c] - ks_c)
                        k1_0 = ls * k1c + om_ls * max(0.0, kappa_own[s, t, 1, s1] - ks_s1)
                        k1_1 = ls * k1c + om_ls * max(0.0, kappa_own[s, t, 1, s2] - ks_s2)
                        k2_0 = ls * k2c + om_ls * max(0.0, kappa_own[s, t, 2, s2] - ks_s2)
                        k2_1 = ls * k2c + om_ls * max(0.0, kappa_own[s, t, 2, s1] - ks_s1)
                    else:
                        k1_0 = ls * kappa_own[s, t, 1, c] + om_ls * kappa_own[s, t, 1, s1]
                        k1_1 = ls * kappa_own[s, t, 1, c] + om_ls * kappa_own[s, t, 1, s2]
                        k2_0 = ls * kappa_own[s, t, 2, c] + om_ls * kappa_own[s, t, 2, s2]
                        k2_1 = ls * kappa_own[s, t, 2, c] + om_ls * kappa_own[s, t, 2, s1]
                    hr = om_e * (w01 * k1_0 + w10 * k2_0) * g1 * inv_mix
                    ha = om_e * (w01 * k1_1 + w10 * k2_1) * g1 * inv_mix
                    het_ref_c[c] = hr
                    het_alt_c[c] = ha
                    het_ref_bar += q_own[c] * hr
                    het_alt_bar += q_own[c] * ha
                ad_bar = 0.0
                inv_pft = 1.0 / prior_for_tot
                post_for_tot = 0.0
                for d in range(D):
                    ad = alt[d, t]
                    ad_bar += (a_for[d] * inv_pft) * ad
                    ad_obs = allele_misread + (1.0 - 2.0 * allele_misread) * ad
                    rf = (
                        (1.0 - ad) * hom_ref + ad * hom_alt
                        + (1.0 - ad_obs) * het_ref_bar + ad_obs * het_alt_bar
                        + c_bg
                    )
                    val = a_for[d] * rf
                    a_for[d] = val
                    post_for_tot += val
                bin_R[k_off, C] = post_for_tot * inv_pft
                ad_obs_bar = allele_misread + (1.0 - 2.0 * allele_misread) * ad_bar
                hom_bar = (1.0 - ad_bar) * hom_ref + ad_bar * hom_alt
                q_tot = 0.0
                for c in range(C):
                    qv = q_own[c] * (
                        hom_bar + (1.0 - ad_obs_bar) * het_ref_c[c] + ad_obs_bar * het_alt_c[c] + c_bg
                    )
                    q_own[c] = qv
                    q_tot += qv
                if q_tot > 0.0:
                    inv_q = 1.0 / q_tot
                    for c in range(C):
                        q_own[c] *= inv_q
                else:
                    for c in range(C):
                        q_own[c] = law_own[t, s, c]
            else:
                num_ref = (
                    w00 * g0 * r_ref[s, t, 0]
                    + (w01 * r_ref[s, t, 1] + w10 * r_ref[s, t, 2]) * g1
                    + w11 * g2 * r_ref[s, t, 3]
                )
                num_alt = (
                    w00 * g0 * r_alt[s, t, 0]
                    + (w01 * r_alt[s, t, 1] + w10 * r_alt[s, t, 2]) * g1
                    + w11 * g2 * r_alt[s, t, 3]
                )
                R_ref = ((1.0 - epsilon) * num_ref + epsilon * bg) / mixed
                R_alt = ((1.0 - epsilon) * num_alt + epsilon * bg) / mixed
                if prior_for_tot > 0.0:
                    post_for_tot = 0.0
                    for d in range(D):
                        ad = alt[d, t]
                        rf = ad * R_alt + (1.0 - ad) * R_ref
                        val = a_for[d] * rf
                        a_for[d] = val
                        post_for_tot += val
                    bin_R[k_off, C] = post_for_tot / prior_for_tot
                else:
                    abg = alt[named, t]
                    bin_R[k_off, C] = abg * R_alt + (1.0 - abg) * R_ref

            tot = 0.0
            for c in range(C):
                tot += a_own[c]
            for d in range(D):
                tot += a_for[d]
            if tot > 0.0:
                ll_untemp += math.log(tot)
                inv_t = 1.0 / tot
                for c in range(C):
                    a_own[c] *= inv_t
                for d in range(D):
                    a_for[d] *= inv_t
            else:
                for c in range(C):
                    a_own[c] = p0 * law_own[t, s, c]
                for d in range(D):
                    a_for[d] = p1 * pi_d[d]

        # Pass 2: compile W x W bin matrix at weight[s, b] (and weight2[s, b] when has_second is True)
        n_str = 2 if has_second else 1
        for str_i in range(n_str):
            w_val = weight[s, b] if str_i == 0 else weight2[s, b]
            current[:, :] = 0.0
            for c in range(W):
                current[c, c] = 1.0
            row_gauge[:] = 0.0
            for k_off in range(klen):
                k = k0 + k_off
                t = int(sched_site[k])
                r_idx_run = int(sched_run[k])
                has_em = t >= 0
                if has_em:
                    for j in range(W):
                        rv = bin_R[k_off, j]
                        weighted[j] = rv if w_val == 1.0 else (rv ** w_val if rv > 0.0 else 0.0)
                row_max[:] = 0.0
                for j in range(W):
                    for r_idx in range(W):
                        moved_m[j, r_idx] = 0.0
                    if r_idx_run >= 0:
                        for i in range(W):
                            coeff = run_chain[r_idx_run, i, j]
                            for r_idx in range(W):
                                moved_m[j, r_idx] += current[i, r_idx] * coeff
                    else:
                        for i in range(W):
                            coeff = chain_trans[t, s, i, j]
                            for r_idx in range(W):
                                moved_m[j, r_idx] += current[i, r_idx] * coeff
                    if has_em:
                        wj = weighted[j]
                        for r_idx in range(W):
                            v = moved_m[j, r_idx] * wj
                            moved_m[j, r_idx] = v
                            if v > row_max[r_idx]:
                                row_max[r_idx] = v
                    else:
                        for r_idx in range(W):
                            v = moved_m[j, r_idx]
                            if v > row_max[r_idx]:
                                row_max[r_idx] = v
                current, moved_m = moved_m, current
                for i in range(W):
                    top = row_max[i]
                    if top == 0.0:
                        row_gauge[i] = -np.inf
                    elif top < 1e-100 or top > 1e100 or k_off + 1 == klen:
                        row_gauge[i] += math.log(top)
                        inv_top = 1.0 / top
                        for j in range(W):
                            current[j, i] *= inv_top
            gauge = -np.inf
            for i in range(W):
                if row_gauge[i] > gauge:
                    gauge = row_gauge[i]
            if not math.isfinite(gauge):
                gauge = 0.0
            if str_i == 0:
                for i in range(W):
                    sc = math.exp(row_gauge[i] - gauge)
                    for j in range(W):
                        matrices[s, p, b, i, j] = current[j, i] * sc
                if any_temper1:
                    apply_bin(matrices, s, p, b, False, id_perm, law_w1, mv_v, work_v, False)
                    tempered = 0.0
                    for c in range(W):
                        tempered += mv_v[c]
                    if tempered > 0.0:
                        scales[s, p, b] = w_val * ll_untemp - math.log(tempered)
                        inv_tm = 1.0 / tempered
                        for c in range(W):
                            law_w1[c] = mv_v[c] * inv_tm
                    else:
                        scales[s, p, b] = gauge
                else:
                    scales[s, p, b] = gauge
            else:
                for i in range(W):
                    sc = math.exp(row_gauge[i] - gauge)
                    for j in range(W):
                        matrices2[s, p, b, i, j] = current[j, i] * sc
                if any_temper2:
                    apply_bin(matrices2, s, p, b, False, id_perm, law_w2, mv_v, work_v, False)
                    tempered = 0.0
                    for c in range(W):
                        tempered += mv_v[c]
                    if tempered > 0.0:
                        scales2[s, p, b] = w_val * ll_untemp - math.log(tempered)
                        inv_tm = 1.0 / tempered
                        for c in range(W):
                            law_w2[c] = mv_v[c] * inv_tm
                    else:
                        scales2[s, p, b] = gauge
                else:
                    scales2[s, p, b] = gauge

@kernel(
    overloads=sigs(
        "i64[1]*4, f64[2], f64[4], f64[3], f64[4]*2, f64[3]*2, f64[2], b[2], f64[3], f64[2], f64[1],"
        " f64*2, f64[2], f64[1], b[1], f64[2]*2, f64[1], i64[2]*2, i64[1]*2, f64[3], f64[2],"
        " f64[3], f64[2], f64[3], f32[5], f64[3], b, f64[2], f32[5], f64[3], b"
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _compile_coherent_bins(
    starts, stops, first, second, alt, transition_own, law_own, chain_trans,
    kappa_own, r_ref, r_alt, loss_site, seen, gl, cohort, miss, epsilon, allele_misread,
    survival, foreign_depth, bypass, initial, weight, pi_d,
    bin_k0, bin_k1, sched_site, sched_run, run_chain, run_for, run_fa, run_fv, run_ff,
    matrices, scales,
    has_second, weight2, matrices2, scales2,
    foreign_het_shift,
):
    """Fixed-recipient-pair coherent foreign read chain compiled into W = C + 1 bin matrices
    and D5P-corrected log scales (M-B02). Across recipient changes the chain propagates only
    foreign occupancy. The destination pair supplies its own fixed-pair donor history, an
    approximation when a foreign read survives across a label switch.

    Pass 1 sweeps untempered sites over each bin with the factored (q_own[C], a_for[D]) belief, pre-composed
    unobserved transition runs (A22-P2), and exact +1 foreign-read minor-class shift on unmissed heterozygous
    configurations plus survivor donor ratios on missed allele-loss branches (when ``foreign_het_shift`` is True;
    balanced foreign hets when False, matching the untempered fixed-pair (C + D)-state likelihood). Pass 2 compiles tempered
    W x W bin matrices and D5P scales for ``weight`` (and ``weight2`` in the same sweep when ``has_second`` is True).
    Parallel over independent (sample, pair) tasks: bit-identical across thread counts.
    """
    samples, pairs, n_bins, W, _ = matrices.shape
    if samples == 0 or pairs == 0 or n_bins == 0:
        return
    C = W - 1
    minor = (C - 3) // 2
    entry_t = max(0, int(starts[0]) - 1)

    shift_h2 = np.arange(C, dtype=np.int64)
    shift_h1 = np.arange(C, dtype=np.int64)
    if C >= 3:
        for j in range(minor):
            shift_h2[1 + j] = 1 + j + 1
            shift_h1[minor + 2 + j] = minor + 2 + j + 1
        shift_h2[1 + minor] = 0
        shift_h1[2 * minor + 2] = 0

    max_klen = 1
    for s_i in range(samples):
        for b_idx in range(n_bins):
            kl = int(bin_k1[s_i, b_idx] - bin_k0[s_i, b_idx])
            if kl > max_klen:
                max_klen = kl

    for task in prange(samples * pairs):
        _compile_coherent_bins_task(
            np.int64(task), stops, first, second, alt, transition_own, law_own, chain_trans,
            kappa_own, r_ref, r_alt, loss_site, gl, cohort, miss, epsilon, allele_misread,
            survival, foreign_depth, bypass, initial, weight, pi_d,
            bin_k0, bin_k1, sched_site, sched_run, run_chain, run_for, run_fa, run_fv, run_ff,
            matrices, scales, has_second, weight2, matrices2, scales2, foreign_het_shift,
            np.int64(entry_t), np.int64(max_klen), shift_h2, shift_h1,
        )


def coherent_site_tables(
    parts, observed, alt, gl, cohort, epsilon, starts, stops, counts, error, loss_site, survival, depth, bypass,
    allele_misread=0.0, miss=None, homozygote_factor=0.0, *,
    het_q=None, het_inv=0.0, apply_gamma=None, is_override=None, gamma_weight=None,
    background_prior: float = FOREIGN_BACKGROUND_PRIOR, donor=None,
):
    """Build site tables and entry law for the coherent foreign read chain (M-B02 + M-B01 gamma anchoring).

    Returns (coherent_tape, initial float64[n, C + 1]).
    """
    trans_own, law_own, class_lik = parts
    trans_own = np.require(trans_own, dtype=np.float64, requirements=("C", "W"))
    law_own = np.require(law_own, dtype=np.float64, requirements=("C", "W"))
    class_lik = np.require(class_lik, dtype=np.float64, requirements=("C", "W"))
    observed = np.require(observed, dtype=np.bool_, requirements=("C", "W"))
    alt = np.require(alt, dtype=np.float64, requirements=("C", "W"))
    gl = np.require(gl, dtype=np.float64, requirements=("C", "W"))
    cohort = np.require(cohort, dtype=np.float64, requirements=("C", "W"))
    counts = np.require(counts, dtype=np.float64, requirements=("C", "W"))
    error = np.require(error, dtype=np.float64, requirements=("C", "W"))
    loss_site = np.require(loss_site, dtype=np.float64, requirements=("C", "W"))
    survival = np.require(survival, dtype=np.float64, requirements=("C", "W"))
    depth = np.require(depth, dtype=np.float64, requirements=("C", "W"))
    bypass = np.require(bypass, dtype=np.bool_, requirements=("C", "W"))
    starts_arr = np.require(starts, dtype=np.int64, requirements=("C", "W"))
    stops_arr = np.require(stops, dtype=np.int64, requirements=("C", "W"))
    miss_arr = (
        np.zeros(observed.shape[1], dtype=np.float64)
        if miss is None
        else np.require(miss, dtype=np.float64, requirements=("C", "W"))
    )

    chain_trans, chain_law = foreign_chain(trans_own, law_own, survival, depth)
    samples, sites = observed.shape
    n_own = law_own.shape[2]
    kappa_own = np.empty((samples, sites, 4, n_own), dtype=np.float64)
    r_ref = np.empty((samples, sites, 4), dtype=np.float64)
    r_alt = np.empty((samples, sites, 4), dtype=np.float64)
    if apply_gamma is not None and bool(np.any(apply_gamma)) and counts.size > 0:
        gamma_site = het_gamma_table(counts, observed, het_q, het_inv, apply_gamma, is_override,
                                     gamma_weight=gamma_weight)
    else:
        gamma_site = np.empty((0, 0), dtype=np.float64)

    if donor is None:
        donor = (np.empty(0, np.int64), np.empty((0, 0, 2), np.float64))
    with bounded_team(samples):
        _build_site_tables_coherent(
            class_lik, law_own, observed, counts, error, loss_site, bypass, gl, miss_arr,
            float(homozygote_factor), float(allele_misread), gamma_site, kappa_own, r_ref, r_alt, *donor,
        )

    if sites > 0:
        entry = max(0, int(starts_arr[0]) - 1) if len(starts_arr) else 0
        initial = np.require(chain_law[entry].copy(), dtype=np.float64, requirements=("C", "W"))
    else:
        initial = np.zeros((samples, n_own + 1), dtype=np.float64)
        initial[:, 0] = 1.0
    initial[bypass] = 0.0
    initial[bypass, 0] = 1.0

    first, second = np.triu_indices(len(alt))
    first_arr = np.require(first, dtype=np.int64, requirements=("C", "W"))
    second_arr = np.require(second, dtype=np.int64, requirements=("C", "W"))
    pi_d = np.require(donor_prior(len(alt), background_prior), dtype=np.float64, requirements=("C", "W"))
    tape = (
        starts_arr, stops_arr, first_arr, second_arr, alt, trans_own, law_own, chain_trans,
        kappa_own, r_ref, r_alt, loss_site, observed, gl, cohort, float(epsilon), float(allele_misread),
        survival, depth, bypass, pi_d, miss_arr,
    )
    return tape, initial


def coherent_bin_matrices(
    tape, initial, weight, bins=None, *, weight2=None, foreign_het_shift: bool = True,
):
    """Compile coherent foreign bin matrices (W = C + 1) and D5P-corrected log scales.

    When ``weight2`` is None, returns ``(matrices, scales)``. When ``weight2`` is provided, compiles both
    strengths inside one Pass 1 site sweep and returns ``((matrices, scales), (matrices2, scales2))``.
    """
    (
        starts, stops, first, second, alt, trans_own, law_own, chain_trans,
        kappa_own, r_ref, r_alt, loss_site, observed, gl, cohort, epsilon, allele_misread,
        survival, depth, bypass, pi_d, miss_arr,
    ) = tape
    initial_arr = np.require(initial, dtype=np.float64, requirements=("C", "W"))
    weight_arr = np.require(weight, dtype=np.float64, requirements=("C", "W"))
    samples = len(initial_arr)
    pairs = len(first)
    n_bins = len(starts)
    width = initial_arr.shape[1]
    matrices = np.empty((samples, pairs, n_bins, width, width), dtype=np.float32)
    scales = np.empty((samples, pairs, n_bins), dtype=np.float64)
    has_second = weight2 is not None
    if has_second:
        weight2_arr = np.require(weight2, dtype=np.float64, requirements=("C", "W"))
        matrices2 = np.empty((samples, pairs, n_bins, width, width), dtype=np.float32)
        scales2 = np.empty((samples, pairs, n_bins), dtype=np.float64)
    else:
        weight2_arr = weight_arr
        matrices2 = np.empty((0, 0, 0, 0, 0), dtype=np.float32)
        scales2 = np.empty((0, 0, 0), dtype=np.float64)
    if samples > 0 and pairs > 0 and n_bins > 0:
        sched_counts = np.empty(samples, dtype=np.int64)
        run_counts = np.empty(samples, dtype=np.int64)
        with bounded_team(samples):
            _plan_coherent_runs(starts, stops, observed, bypass, sched_counts, run_counts)
        sched_offsets = np.zeros(samples, dtype=np.int64)
        run_offsets = np.zeros(samples, dtype=np.int64)
        if samples > 1:
            np.cumsum(sched_counts[:-1], out=sched_offsets[1:])
            np.cumsum(run_counts[:-1], out=run_offsets[1:])
        total_sched = int(sched_offsets[-1] + sched_counts[-1])
        total_runs = int(run_offsets[-1] + run_counts[-1])
        bin_k0 = np.empty((samples, n_bins), dtype=np.int64)
        bin_k1 = np.empty((samples, n_bins), dtype=np.int64)
        sched_site = np.empty(total_sched, dtype=np.int64)
        sched_run = np.empty(total_sched, dtype=np.int64)
        n_own = width - 1
        need_fown = bool(foreign_het_shift) and total_runs > 0 and bool(np.any((depth > 0.0) & (~bypass)))
        run_chain = np.empty((total_runs, width, width), dtype=np.float64)
        run_for = np.empty((total_runs, 3), dtype=np.float64)
        run_fa = np.empty((total_runs if need_fown else 0, n_own, n_own), dtype=np.float64)
        run_fv = np.empty((total_runs if need_fown else 0, n_own), dtype=np.float64)
        run_ff = np.empty((total_runs if need_fown else 0, n_own, n_own), dtype=np.float64)
        with bounded_team(samples):
            _fill_coherent_runs(
                starts, stops, observed, bypass, trans_own, law_own, chain_trans, survival, depth,
                sched_offsets, run_offsets, bin_k0, bin_k1, sched_site, sched_run,
                run_chain, run_for, bool(need_fown), run_fa, run_fv, run_ff,
            )
        with bounded_team(samples * pairs):
            _compile_coherent_bins(
                starts, stops, first, second, alt, trans_own, law_own, chain_trans,
                kappa_own, r_ref, r_alt, loss_site, observed, gl, cohort, miss_arr,
                float(epsilon), float(allele_misread), survival, depth, bypass, initial_arr, weight_arr, pi_d,
                bin_k0, bin_k1, sched_site, sched_run, run_chain, run_for, run_fa, run_fv, run_ff,
                matrices, scales, bool(has_second), weight2_arr, matrices2, scales2, bool(foreign_het_shift),
            )
    if bins is not None:
        matrices = np.ascontiguousarray(matrices[:, :, bins])
        scales = np.ascontiguousarray(scales[:, :, bins])
        if has_second:
            matrices2 = np.ascontiguousarray(matrices2[:, :, bins])
            scales2 = np.ascontiguousarray(scales2[:, :, bins])
    if has_second:
        return (matrices, scales), (matrices2, scales2)
    return matrices, scales
