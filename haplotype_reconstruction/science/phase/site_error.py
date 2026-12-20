"""Contig spike-and-slab fit of wrong-read excess from painted homozygotes under the painting's label posterior."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from heapq import heappop, heappush
import math
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logsumexp

from ...core.kernels import kernel, overload_table
from ...core.numerics import log_add
from ..shared.cohort import dosage_frequencies, gather_laws
from ..shared.observation import count_log_likelihoods, hom_log_likelihood, miss_likelihoods
from ..shared.yield_loss import _BB_LGAMMA_INV_MIN, _rising_log_sum
from .inputs import _state_allele_probs
from .parameters import SITE_ERROR_BATCH, SITE_ERROR_BISECTIONS, SITE_ERROR_PREVALENCE_BOUNDARY

_OVERLOADS = overload_table(
    {
        "_lse3": "f64*3",
        "_apply_miss_logs": "f64*5",
        "_score_kernel": "i64[2]*2, f64[1]*2, f64, f64[3], f64[2], f64[3]:?, f64[1], f64[1], f64, f64[1], f64",
        "_solve_mode_and_prep": "f64[1]:?, i64",
        "_eval_ell_diff_single": "f64[1]:?, f64[1], f64*4",
        "_eval_ell_diff_batch": "f64[1]:?, f64[1], f64*2, f64[1]*2",
    }
)

_GL_X24, _GL_W24 = (np.ascontiguousarray(arr, dtype=np.float64) for arr in np.polynomial.legendre.leggauss(24))


@dataclass(frozen=True)
class SiteErrorFit:
    """Contig spike-and-slab wrong-read excess fit weighted smoothly by the 1D Jeffreys marginal Bayes factor.

    direction: int8 [L], summary winning homozygote dosage (0 or 2) above ``site_error_direction_posterior``, else -1.
    rate: float64 [L], conditional posterior mean excess rate for summary-selected sites, else 0.
    probability: float64 [L], model-averaged winning direction posterior probability when prevalence > 0, else 0.
    prevalence: float, model-averaged slab prevalence ``expit(gain) * pi_hat`` in [0, 1] (0 when ``pi_hat == 0`` or ``L == 0``).
    gain: float, exact parameter-free 1D Jeffreys marginal log Bayes factor (nats; 0 when ``L == 0``).
    p_err: optional float64 [L, 2], continuous model-averaged per-site error posteriors ``(P(err0 | data), P(err2 | data))`` (D10-02).
    mean_rates: optional float64 [L, 2], conditional posterior mean excess rates for ``(dir=0, dir=2)`` (D10-02/03).
    """

    direction: np.ndarray
    rate: np.ndarray
    probability: np.ndarray
    prevalence: float
    gain: float
    p_err: np.ndarray | None = None
    mean_rates: np.ndarray | None = None


# Bound per-worker _project / _score sample scratch (~3.9 MiB/worker at SITE_ERROR_BATCH=384, P=4 vs ~146 MiB).
_SITE_ERROR_SAMPLE_CHUNK = 64


def _project_hits(painting, positions, *, components=None):
    """Precompute ``(component, bins, sites, state_alleles)`` overlap tuples once per site block."""
    n_pos = len(positions)
    if not n_pos:
        return []
    pos_lo = positions[0]
    pos_hi = positions[-1]
    hits = []
    for component in painting.components if components is None else components:
        if not component.bins.n_bins:
            continue
        panel = component.panel
        panel_pos = panel.positions
        if not len(panel_pos) or panel_pos[-1] < pos_lo or panel_pos[0] > pos_hi:
            continue
        left = int(np.searchsorted(panel_pos, pos_lo, side="left"))
        right = int(np.searchsorted(panel_pos, pos_hi, side="right"))
        if left >= right:
            continue
        p_slice = panel_pos[left:right]
        if len(p_slice) <= n_pos:
            pos_idx = np.searchsorted(positions, p_slice)
            hit = (pos_idx < n_pos) & (positions[np.minimum(pos_idx, n_pos - 1)] == p_slice)
            sites = pos_idx[hit]
            columns = np.flatnonzero(hit)
        else:
            col_idx = np.searchsorted(p_slice, positions)
            hit = (col_idx < len(p_slice)) & (p_slice[np.minimum(col_idx, len(p_slice) - 1)] == positions)
            sites = np.flatnonzero(hit)
            columns = col_idx[hit]
        if not len(sites):
            continue
        bins = np.searchsorted(component.bins.edges, positions[sites], side="right") - 1
        inside = (bins >= 0) & (bins < component.bins.n_bins)
        bins, sites, columns = bins[inside], sites[inside], columns[inside] + left
        if not len(sites):
            continue
        p_ref, p_alt = _state_allele_probs(component.states, panel.released[:, columns], component.states.n_states)
        hits.append((component, bins, sites, p_ref, p_alt))
    return hits


def _fill_projected_weights(hits, weights, s0: int, s1: int, dst_offset: int) -> None:
    """Populate ``weights[dst_offset : dst_offset + (s1 - s0)]`` for sample slice ``[s0, s1)``."""
    sl = slice(s0, s1)
    dst = slice(dst_offset, dst_offset + (s1 - s0))
    for component, bins, sites, p_ref, p_alt in hits:
        elig_c = np.asarray(component.eligible[sl], dtype=bool)
        if not np.any(elig_c):
            weights[dst, sites, :] = 0.0
            continue
        pairs = np.asarray(component.pair_states[sl, bins])
        masses = np.where(elig_c[:, None, None], np.asarray(component.pair_masses[sl, bins], dtype=np.float64), 0.0)
        site = np.arange(len(sites))[None, :, None]
        r0, a0 = p_ref[pairs[..., 0], site], p_alt[pairs[..., 0], site]
        r1, a1 = p_ref[pairs[..., 1], site], p_alt[pairs[..., 1], site]
        weights[dst, sites, 0] = (masses * (r0 * r1)).sum(axis=2)
        weights[dst, sites, 1] = (masses * (r0 * a1 + a0 * r1)).sum(axis=2)
        weights[dst, sites, 2] = (masses * (a0 * a1)).sum(axis=2)


def _project(painting, positions, *, components=None):
    """(weights float64 [N, L, 3], redraw float): each cell's painted dosage masses (dosage 0, 1, 2) and the
    uniform redraw weight ``painting.robustness_epsilon`` of a painted genotype (4.36).

    The painting's label posterior, not its release: at the site's bin each stored top faithful pair {x, y}
    (pair_states / pair_masses) whose two states have known alleles on the original panel (the common allele of each
    state's rows; BACKGROUND unknown) is painted dosage a(x) + a(y), and ``weights`` sums the masses painted 0, 1 and
    2. The rest of the bin's posterior, 1 - weights.sum(-1) (pairs with an unknown allele, and the remainder 1 - the
    stored top masses: other pairs and every panel-error state), has an unknown painted dosage (_score). A painted
    genotype departs to the cohort law with the painting's outlier rate (redraw = eps).
    """
    n_samples = len(painting.sample_ids)
    weights = np.zeros((n_samples, len(positions), 3))
    hits = _project_hits(painting, positions, components=components)
    if hits and n_samples > 0:
        step = max(1, int(_SITE_ERROR_SAMPLE_CHUNK))
        for s0 in range(0, n_samples, step):
            _fill_projected_weights(hits, weights, s0, min(n_samples, s0 + step), s0)
    return weights, float(painting.robustness_epsilon)


_DEFAULT_PROJECT = _project


@kernel(overloads=_OVERLOADS["_lse3"], cache=True, inline="always", nogil=True)
def _lse3(a, b, c):
    return log_add(log_add(a, b), c)


@kernel(overloads=_OVERLOADS["_apply_miss_logs"], cache=True, inline="always", nogil=True)
def _apply_miss_logs(r0, r1, r2, m, hf):
    """Apply the signed allele-loss channel (miss_unordered) to one cell's log likelihoods."""
    if m == 0.0:
        return r0, r1, r2
    rate = m if m > 0.0 else -m
    log_r = math.log(rate) if rate > 0.0 else -np.inf
    log_1mr = math.log1p(-rate) if rate < 1.0 else -np.inf
    lost = rate * hf
    log_l = math.log(lost) if lost > 0.0 else -np.inf
    log_1ml = math.log1p(-lost) if lost < 1.0 else -np.inf
    if m > 0.0:
        o1 = log_add(log_1mr + r1, log_r + r0)
        o2 = log_add(log_1ml + r2, log_l + r0) if hf != 0.0 else r2
        return r0, o1, o2
    o1 = log_add(log_1mr + r1, log_r + r2)
    o0 = log_add(log_1ml + r0, log_l + r2) if hf != 0.0 else r0
    return o0, o1, r2


@kernel(overloads=_OVERLOADS["_score_kernel"], cache=True, nogil=True)
def _score_kernel(ref, alt, error, balance, inverse, weights, redraw, cohort, eligible, rates, allele_misread, miss, hf):
    """Fused zero-allocation site_error._score kernel (clean + allele-loss, binomial + beta-binomial, GIL-free)."""
    N, L = ref.shape
    R = rates.shape[0]
    out = np.zeros((L, 2, R), dtype=np.float64)

    d = allele_misread
    m_same = (1.0 - d) * (1.0 - d)
    m_one = d * (1.0 - d)
    m_both = d * d
    clean = np.empty((3, 3), dtype=np.float64)
    clean[0, 0], clean[0, 1], clean[0, 2] = m_same, 2.0 * m_one, m_both
    clean[1, 0], clean[1, 1], clean[1, 2] = m_one, m_same + m_both, m_one
    clean[2, 0], clean[2, 1], clean[2, 2] = m_both, 2.0 * m_one, m_same

    use_bb = inverse > 0.0
    use_lgamma = inverse >= _BB_LGAMMA_INV_MIN
    conc = 1.0 / inverse if use_lgamma else 0.0
    lg_c = math.lgamma(conc) if use_lgamma else 0.0
    log_err = np.empty(N, dtype=np.float64)
    log_1merr = np.empty(N, dtype=np.float64)
    log_bal = np.empty(N, dtype=np.float64)
    log_1mbal = np.empty(N, dtype=np.float64)
    p_b = np.zeros(N, dtype=np.float64)
    q_b = np.zeros(N, dtype=np.float64)
    lg_pb = np.zeros(N, dtype=np.float64)
    lg_qb = np.zeros(N, dtype=np.float64)
    log_ex = np.empty((N, R), dtype=np.float64)
    log_1mex = np.empty((N, R), dtype=np.float64)
    for n in range(N):
        en = error[n]
        bn = balance[n]
        log_err[n] = math.log(en) if en > 0.0 else -np.inf
        log_1merr[n] = math.log1p(-en) if en < 1.0 else -np.inf
        log_bal[n] = math.log(bn) if bn > 0.0 else -np.inf
        log_1mbal[n] = math.log1p(-bn) if bn < 1.0 else -np.inf
        if use_lgamma and 0.0 < bn < 1.0:
            pb = bn * conc
            qb = (1.0 - bn) * conc
            p_b[n] = pb
            q_b[n] = qb
            lg_pb[n] = math.lgamma(pb)
            lg_qb[n] = math.lgamma(qb)
        span = 1.0 - 2.0 * en
        for step in range(R):
            ex = en + span * rates[step]
            log_ex[n, step] = math.log(ex) if ex > 0.0 else -np.inf
            log_1mex[n, step] = math.log1p(-ex) if ex < 1.0 else -np.inf

    rd_scalar = redraw.shape[0] == 1 and redraw.shape[1] == 1
    rd0 = redraw[0, 0] if rd_scalar else 0.0
    for n in range(N):
        sample_weight = eligible[n]
        if sample_weight <= 0.0:
            continue
        le_n = log_err[n]
        l1e_n = log_1merr[n]
        lb_n = log_bal[n]
        l1b_n = log_1mbal[n]
        bn_n = balance[n]
        use_bb_n = use_bb and 0.0 < bn_n < 1.0
        pb_n = p_b[n]
        qb_n = q_b[n]
        lgp_n = lg_pb[n]
        lgq_n = lg_qb[n]
        for j in range(L):
            r_cnt = ref[n, j]
            a_cnt = alt[n, j]
            if r_cnt <= 0 and a_cnt <= 0:
                continue
            w0 = weights[n, j, 0]
            w1 = weights[n, j, 1]
            w2 = weights[n, j, 2]
            if w0 + w2 <= 0.0:
                continue

            r0 = (a_cnt * le_n if a_cnt > 0 else 0.0) + (r_cnt * l1e_n if r_cnt > 0 else 0.0)
            r2 = (r_cnt * le_n if r_cnt > 0 else 0.0) + (a_cnt * l1e_n if a_cnt > 0 else 0.0)
            if use_bb_n:
                if use_lgamma:
                    r1 = (
                        (math.lgamma(a_cnt + pb_n) - lgp_n)
                        + (math.lgamma(r_cnt + qb_n) - lgq_n)
                        - (math.lgamma(a_cnt + r_cnt + conc) - lg_c)
                    )
                else:
                    r1 = (
                        _rising_log_sum(a_cnt, bn_n, inverse)
                        + _rising_log_sum(r_cnt, 1.0 - bn_n, inverse)
                        - _rising_log_sum(a_cnt + r_cnt, 1.0, inverse)
                    )
            else:
                r1 = (a_cnt * lb_n if a_cnt > 0 else 0.0) + (r_cnt * l1b_n if r_cnt > 0 else 0.0)

            rd = rd0 if rd_scalar else redraw[n, j]
            keep = 1.0 - rd
            c0 = cohort[n, j, 0]
            c1 = cohort[n, j, 1]
            c2 = cohort[n, j, 2]
            mj = miss[j]

            if mj == 0.0:
                if w0 == 1.0 or w2 == 1.0:
                    d_idx = 0 if w0 == 1.0 else 2
                    p0 = rd * c0 + keep * clean[d_idx, 0]
                    p1 = rd * c1 + keep * clean[d_idx, 1]
                    p2 = rd * c2 + keep * clean[d_idx, 2]
                    lp0 = math.log(p0) if p0 > 0.0 else -np.inf
                    lp1 = math.log(p1) if p1 > 0.0 else -np.inf
                    lp2 = math.log(p2) if p2 > 0.0 else -np.inf
                    j0 = r0 + lp0
                    j1 = r1 + lp1
                    j2 = r2 + lp2
                    base = _lse3(j0, j1, j2)
                    if not math.isfinite(base):
                        continue
                    oth0 = log_add(j1, j2)
                    oth1 = log_add(j1, j0)
                    for step in range(R):
                        le = log_ex[n, step]
                        l1e = log_1mex[n, step]
                        adj0 = (a_cnt * le if a_cnt > 0 else 0.0) + (r_cnt * l1e if r_cnt > 0 else 0.0)
                        adj1 = (r_cnt * le if r_cnt > 0 else 0.0) + (a_cnt * l1e if a_cnt > 0 else 0.0)
                        out[j, 0, step] += sample_weight * (log_add(oth0, lp0 + adj0) - base)
                        out[j, 1, step] += sample_weight * (log_add(oth1, lp2 + adj1) - base)
                else:
                    wu = 1.0 - (w0 + w1 + w2)
                    if wu < 0.0:
                        wu = 0.0
                    rest = -np.inf
                    if w1 > 0.0:
                        q0 = rd * c0 + keep * clean[1, 0]
                        q1 = rd * c1 + keep * clean[1, 1]
                        q2 = rd * c2 + keep * clean[1, 2]
                        n1 = _lse3(
                            r0 + (math.log(q0) if q0 > 0.0 else -np.inf),
                            r1 + (math.log(q1) if q1 > 0.0 else -np.inf),
                            r2 + (math.log(q2) if q2 > 0.0 else -np.inf),
                        )
                        rest = log_add(rest, math.log(w1) + n1)
                    if wu > 0.0:
                        nu = _lse3(
                            r0 + (math.log(c0) if c0 > 0.0 else -np.inf),
                            r1 + (math.log(c1) if c1 > 0.0 else -np.inf),
                            r2 + (math.log(c2) if c2 > 0.0 else -np.inf),
                        )
                        rest = log_add(rest, math.log(wu) + nu)
                    lw0 = math.log(w0) if w0 > 0.0 else -np.inf
                    lw2 = math.log(w2) if w2 > 0.0 else -np.inf
                    n0 = -np.inf
                    lp0_0 = lp2_0 = oth0_0 = oth1_0 = -np.inf
                    if w0 > 0.0:
                        p0 = rd * c0 + keep * clean[0, 0]
                        p1 = rd * c1 + keep * clean[0, 1]
                        p2 = rd * c2 + keep * clean[0, 2]
                        lp0_0 = math.log(p0) if p0 > 0.0 else -np.inf
                        lp1_0 = math.log(p1) if p1 > 0.0 else -np.inf
                        lp2_0 = math.log(p2) if p2 > 0.0 else -np.inf
                        j0 = r0 + lp0_0
                        j1 = r1 + lp1_0
                        j2 = r2 + lp2_0
                        n0 = _lse3(j0, j1, j2)
                        oth0_0 = log_add(j1, j2)
                        oth1_0 = log_add(j1, j0)
                    n2 = -np.inf
                    lp0_2 = lp2_2 = oth0_2 = oth1_2 = -np.inf
                    if w2 > 0.0:
                        p0 = rd * c0 + keep * clean[2, 0]
                        p1 = rd * c1 + keep * clean[2, 1]
                        p2 = rd * c2 + keep * clean[2, 2]
                        lp0_2 = math.log(p0) if p0 > 0.0 else -np.inf
                        lp1_2 = math.log(p1) if p1 > 0.0 else -np.inf
                        lp2_2 = math.log(p2) if p2 > 0.0 else -np.inf
                        j0 = r0 + lp0_2
                        j1 = r1 + lp1_2
                        j2 = r2 + lp2_2
                        n2 = _lse3(j0, j1, j2)
                        oth0_2 = log_add(j1, j2)
                        oth1_2 = log_add(j1, j0)
                    null_v = _lse3(lw0 + n0 if w0 > 0.0 else -np.inf, lw2 + n2 if w2 > 0.0 else -np.inf, rest)
                    if not math.isfinite(null_v):
                        continue
                    for step in range(R):
                        le = log_ex[n, step]
                        l1e = log_1mex[n, step]
                        adj0 = (a_cnt * le if a_cnt > 0 else 0.0) + (r_cnt * l1e if r_cnt > 0 else 0.0)
                        adj1 = (r_cnt * le if r_cnt > 0 else 0.0) + (a_cnt * l1e if a_cnt > 0 else 0.0)
                        a0_0 = lw0 + log_add(oth0_0, lp0_0 + adj0) if w0 > 0.0 else -np.inf
                        a0_2 = lw2 + log_add(oth0_2, lp0_2 + adj0) if w2 > 0.0 else -np.inf
                        out[j, 0, step] += sample_weight * (_lse3(a0_0, a0_2, rest) - null_v)
                        a1_0 = lw0 + log_add(oth1_0, lp2_0 + adj1) if w0 > 0.0 else -np.inf
                        a1_2 = lw2 + log_add(oth1_2, lp2_2 + adj1) if w2 > 0.0 else -np.inf
                        out[j, 1, step] += sample_weight * (_lse3(a1_0, a1_2, rest) - null_v)
            else:
                cr0, cr1, cr2 = _apply_miss_logs(r0, r1, r2, mj, hf)
                if w0 == 1.0 or w2 == 1.0:
                    d_idx = 0 if w0 == 1.0 else 2
                    p0 = rd * c0 + keep * clean[d_idx, 0]
                    p1 = rd * c1 + keep * clean[d_idx, 1]
                    p2 = rd * c2 + keep * clean[d_idx, 2]
                    lp0 = math.log(p0) if p0 > 0.0 else -np.inf
                    lp1 = math.log(p1) if p1 > 0.0 else -np.inf
                    lp2 = math.log(p2) if p2 > 0.0 else -np.inf
                    base = _lse3(cr0 + lp0, cr1 + lp1, cr2 + lp2)
                    if not math.isfinite(base):
                        continue
                    for step in range(R):
                        le = log_ex[n, step]
                        l1e = log_1mex[n, step]
                        adj0 = (a_cnt * le if a_cnt > 0 else 0.0) + (r_cnt * l1e if r_cnt > 0 else 0.0)
                        adj1 = (r_cnt * le if r_cnt > 0 else 0.0) + (a_cnt * l1e if a_cnt > 0 else 0.0)
                        a0, a1, a2 = _apply_miss_logs(adj0, r1, r2, mj, hf)
                        out[j, 0, step] += sample_weight * (_lse3(a0 + lp0, a1 + lp1, a2 + lp2) - base)
                        b0, b1, b2 = _apply_miss_logs(r0, r1, adj1, mj, hf)
                        out[j, 1, step] += sample_weight * (_lse3(b0 + lp0, b1 + lp1, b2 + lp2) - base)
                else:
                    wu = 1.0 - (w0 + w1 + w2)
                    if wu < 0.0:
                        wu = 0.0
                    rest = -np.inf
                    if w1 > 0.0:
                        q0 = rd * c0 + keep * clean[1, 0]
                        q1 = rd * c1 + keep * clean[1, 1]
                        q2 = rd * c2 + keep * clean[1, 2]
                        n1 = _lse3(
                            cr0 + (math.log(q0) if q0 > 0.0 else -np.inf),
                            cr1 + (math.log(q1) if q1 > 0.0 else -np.inf),
                            cr2 + (math.log(q2) if q2 > 0.0 else -np.inf),
                        )
                        rest = log_add(rest, math.log(w1) + n1)
                    if wu > 0.0:
                        nu = _lse3(
                            cr0 + (math.log(c0) if c0 > 0.0 else -np.inf),
                            cr1 + (math.log(c1) if c1 > 0.0 else -np.inf),
                            cr2 + (math.log(c2) if c2 > 0.0 else -np.inf),
                        )
                        rest = log_add(rest, math.log(wu) + nu)
                    lw0 = math.log(w0) if w0 > 0.0 else -np.inf
                    lw2 = math.log(w2) if w2 > 0.0 else -np.inf
                    n0 = -np.inf
                    lp0_0 = lp1_0 = lp2_0 = -np.inf
                    if w0 > 0.0:
                        p0 = rd * c0 + keep * clean[0, 0]
                        p1 = rd * c1 + keep * clean[0, 1]
                        p2 = rd * c2 + keep * clean[0, 2]
                        lp0_0 = math.log(p0) if p0 > 0.0 else -np.inf
                        lp1_0 = math.log(p1) if p1 > 0.0 else -np.inf
                        lp2_0 = math.log(p2) if p2 > 0.0 else -np.inf
                        n0 = _lse3(cr0 + lp0_0, cr1 + lp1_0, cr2 + lp2_0)
                    n2 = -np.inf
                    lp0_2 = lp1_2 = lp2_2 = -np.inf
                    if w2 > 0.0:
                        p0 = rd * c0 + keep * clean[2, 0]
                        p1 = rd * c1 + keep * clean[2, 1]
                        p2 = rd * c2 + keep * clean[2, 2]
                        lp0_2 = math.log(p0) if p0 > 0.0 else -np.inf
                        lp1_2 = math.log(p1) if p1 > 0.0 else -np.inf
                        lp2_2 = math.log(p2) if p2 > 0.0 else -np.inf
                        n2 = _lse3(cr0 + lp0_2, cr1 + lp1_2, cr2 + lp2_2)
                    null_v = _lse3(lw0 + n0 if w0 > 0.0 else -np.inf, lw2 + n2 if w2 > 0.0 else -np.inf, rest)
                    if not math.isfinite(null_v):
                        continue
                    for step in range(R):
                        le = log_ex[n, step]
                        l1e = log_1mex[n, step]
                        adj0 = (a_cnt * le if a_cnt > 0 else 0.0) + (r_cnt * l1e if r_cnt > 0 else 0.0)
                        adj1 = (r_cnt * le if r_cnt > 0 else 0.0) + (a_cnt * l1e if a_cnt > 0 else 0.0)
                        a0, a1, a2 = _apply_miss_logs(adj0, r1, r2, mj, hf)
                        a0_0 = lw0 + _lse3(a0 + lp0_0, a1 + lp1_0, a2 + lp2_0) if w0 > 0.0 else -np.inf
                        a0_2 = lw2 + _lse3(a0 + lp0_2, a1 + lp1_2, a2 + lp2_2) if w2 > 0.0 else -np.inf
                        out[j, 0, step] += sample_weight * (_lse3(a0_0, a0_2, rest) - null_v)
                        b0, b1, b2 = _apply_miss_logs(r0, r1, adj1, mj, hf)
                        a1_0 = lw0 + _lse3(b0 + lp0_0, b1 + lp1_0, b2 + lp2_0) if w0 > 0.0 else -np.inf
                        a1_2 = lw2 + _lse3(b0 + lp0_2, b1 + lp1_2, b2 + lp2_2) if w2 > 0.0 else -np.inf
                        out[j, 1, step] += sample_weight * (_lse3(a1_0, a1_2, rest) - null_v)
    return out


def _score(ref, alt, error, balance, inverse, weights, redraw, cohort, eligible, rates, allele_misread=0.0, miss=None,
           homozygote_factor=0.0):
    """Sum each direction/rate's marginal log likelihood ratio in sample order. ``weights`` [N, L, 3] / ``redraw``
    [N, L] (_project): a cell painted dosage d with mass w_d (d = 0, 1, 2) and an unknown dosage with mass w_u = 1 -
    sum_d w_d has the likelihood ratio (w_0 L1_0 + w_2 L1_2 + C) / (w_0 L0_0 + w_2 L0_2 + C), C = w_1 L0_1 + w_u L0_u.
    L0_d is the marginal likelihood of the cell's reads under the genotype prior of a cell painted d (redraw x cohort
    law + (1 - redraw) x the painted genotype through the misread channel), L0_u under the cohort law, and L1_d the
    same under a site error. As for a released heterozygote, the painted-heterozygote and unknown parts carry no site
    evidence (the same likelihood under both hypotheses), but every part is weighted by how well it explains the
    reads. A cell painted homozygote d with mass 1 has the ratio L1_d / L0_d exactly; a cell without painted
    homozygote mass is skipped. ``miss`` [L]: the sites' allele-loss rates (refit fr09; None or 0: the clean law),
    applied to both hypotheses. Each sample contributes its remaining clean fraction
    of the log likelihood ratio, with zero contribution for an excluded library."""
    ref_raw = np.asarray(ref)
    alt_raw = np.asarray(alt)
    n_samples, n_sites = int(ref_raw.shape[0]), int(ref_raw.shape[1])
    err_a = np.ascontiguousarray(error, dtype=np.float64)
    bal_a = np.ascontiguousarray(balance, dtype=np.float64)
    rd_raw = np.asarray(redraw, dtype=np.float64)
    rd_scalar = np.ascontiguousarray(rd_raw.reshape(1, 1), dtype=np.float64) if rd_raw.ndim == 0 else None
    rd_b = (
        None
        if rd_scalar is not None
        else (rd_raw if rd_raw.shape == (n_samples, n_sites) else np.broadcast_to(rd_raw, (n_samples, n_sites)))
    )
    coh_b = np.broadcast_to(np.asarray(cohort, dtype=np.float64), (n_samples, n_sites, 3))
    el_a = np.ascontiguousarray(eligible, dtype=np.float64)
    rates_a = np.ascontiguousarray(rates, dtype=np.float64)
    miss_a = (
        np.zeros(n_sites, dtype=np.float64)
        if miss is None
        else np.ascontiguousarray(miss, dtype=np.float64)
    )
    step = max(1, int(_SITE_ERROR_SAMPLE_CHUNK))
    if n_samples <= step:
        return _score_kernel(
            np.ascontiguousarray(ref_raw, dtype=np.int64),
            np.ascontiguousarray(alt_raw, dtype=np.int64),
            err_a, bal_a, float(inverse),
            np.ascontiguousarray(weights, dtype=np.float64),
            rd_scalar if rd_scalar is not None else np.require(rd_b, dtype=np.float64, requirements=("C", "W")),
            np.ascontiguousarray(coh_b, dtype=np.float64),
            el_a, rates_a, float(allele_misread), miss_a, float(homozygote_factor),
        )
    out = np.zeros((n_sites, 2, int(rates_a.shape[0])), dtype=np.float64)
    for s0 in range(0, n_samples, step):
        s1 = min(n_samples, s0 + step)
        el_s = el_a[s0:s1]
        if not np.any(el_s):
            continue
        out += _score_kernel(
            np.ascontiguousarray(ref_raw[s0:s1], dtype=np.int64),
            np.ascontiguousarray(alt_raw[s0:s1], dtype=np.int64),
            err_a[s0:s1], bal_a[s0:s1], float(inverse),
            np.ascontiguousarray(weights[s0:s1], dtype=np.float64),
            rd_scalar if rd_scalar is not None else np.require(rd_b[s0:s1], dtype=np.float64, requirements=("C", "W")),
            np.ascontiguousarray(coh_b[s0:s1], dtype=np.float64),
            el_s, rates_a, float(allele_misread), miss_a, float(homozygote_factor),
        )
    return out


@kernel(overloads=_OVERLOADS["_solve_mode_and_prep"], cache=True, nogil=True)
def _solve_mode_and_prep(log_bayes, max_iter):
    """Single-pass prep + safeguarded Newton-Raphson in theta = arcsin(sqrt(pi)) for the unique MLE mode."""
    L = log_bayes.shape[0]
    exp_neg_abs = np.empty(L, dtype=np.float64)
    b_max = -np.inf
    b_min = np.inf
    any_nz = False
    n_pos = 0
    d0 = 0.0
    d0_overflow = False
    d1 = 0.0
    d1_underflow = False
    for j in range(L):
        bj = log_bayes[j]
        if bj != 0.0:
            any_nz = True
        if bj > b_max:
            b_max = bj
        if bj < b_min:
            b_min = bj
        if bj > 0.0:
            n_pos += 1
            if bj < 745.0:
                e = math.exp(-bj)
                exp_neg_abs[j] = e
                df = -math.expm1(-bj) if bj < 1e-4 else (1.0 - e)
            else:
                exp_neg_abs[j] = 0.0
                df = 1.0
            if not d0_overflow:
                if bj > 700.0:
                    d0_overflow = True
                else:
                    d0 += math.expm1(bj)
            d1 += df
        elif bj < 0.0:
            if bj > -745.0:
                e = math.exp(bj)
                exp_neg_abs[j] = e
                df = math.expm1(bj) if bj > -1e-4 else (e - 1.0)
            else:
                exp_neg_abs[j] = 0.0
                df = -1.0
            d0 += df
            if not d1_underflow:
                if bj < -700.0:
                    d1_underflow = True
                else:
                    d1 += -math.expm1(-bj)
        else:
            exp_neg_abs[j] = 1.0

    if not any_nz:
        return 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, exp_neg_abs

    d0_pos = d0_overflow or (d0 > 0.0)
    d1_neg = d1_underflow or (d1 < 0.0)
    half_pi = 0.5 * math.pi
    quarter_pi = 0.25 * math.pi

    if not d0_pos:
        theta_hat, pi_hat, om_pi_hat = 0.0, 0.0, 1.0
    elif not d1_neg:
        theta_hat, pi_hat, om_pi_hat = half_pi, 1.0, 0.0
    else:
        lo = 0.0
        hi = half_pi
        p0 = min(max(n_pos / float(L), 1e-8), 1.0 - 1e-8)
        th = math.asin(math.sqrt(p0))
        for _ in range(max_iter):
            if th > quarter_pi:
                phi = half_pi - th
                s, c = math.cos(phi), math.sin(phi)
            else:
                s, c = math.sin(th), math.cos(th)
            p = s * s
            q = c * c
            g1 = 0.0
            g2 = 0.0
            for j in range(L):
                bj = log_bayes[j]
                if bj == 0.0:
                    continue
                e = exp_neg_abs[j]
                if bj > 0.0:
                    w = p + q * e
                    df = -math.expm1(-bj) if bj < 1e-4 else (1.0 - e)
                else:
                    w = p * e + q
                    df = math.expm1(bj) if bj > -1e-4 else (e - 1.0)
                if w > 1e-150:
                    r = df / w
                    g1 += r
                    g2 += r * r
                else:
                    r = (1.0 / p if p > 1e-150 else 1e150) if bj > 0.0 else (-1.0 / q if q > 1e-150 else -1e150)
                    g1 += r
                    g2 += r * r
            if g1 > 0.0:
                lo = th
            else:
                hi = th
            if hi - lo <= 1e-15 * max(1.0, th):
                break
            if g2 > 0.0 and s * c > 0.0:
                dth = g1 / (g2 * 2.0 * s * c)
                cand = th + dth
                if lo < cand < hi:
                    th = cand
                    if abs(dth) <= 1e-15 * max(1.0, th):
                        break
                    continue
            th = 0.5 * (lo + hi)
        theta_hat = th
        if theta_hat > quarter_pi:
            phi = half_pi - theta_hat
            s, c = math.cos(phi), math.sin(phi)
        else:
            s, c = math.sin(theta_hat), math.cos(theta_hat)
        pi_hat = s * s
        om_pi_hat = c * c

    log_ph = math.log(pi_hat) if pi_hat > 0.0 else -np.inf
    log_qh = math.log(om_pi_hat) if om_pi_hat > 0.0 else -np.inf
    l_acc = 0.0
    l_comp = 0.0
    g1 = 0.0
    g2 = 0.0
    for j in range(L):
        bj = log_bayes[j]
        if bj == 0.0:
            continue
        e = exp_neg_abs[j]
        if bj > 0.0:
            sl, sp = 1.0, e
            df = -math.expm1(-bj) if bj < 1e-4 else (1.0 - e)
            mb = bj
        else:
            sl, sp = e, 1.0
            df = math.expm1(bj) if bj > -1e-4 else (e - 1.0)
            mb = 0.0
        vh = om_pi_hat * sp + pi_hat * sl
        if bj < 0.0 and pi_hat < 0.5:
            term = math.log1p(pi_hat * df)
        elif bj > 0.0 and om_pi_hat < 0.5:
            term = bj + math.log1p(-om_pi_hat * df)
        elif vh > 1e-300:
            term = mb + math.log(vh)
        else:
            term = log_add(log_qh, log_ph + bj)
        if math.isfinite(term):
            y = term - l_comp
            t = l_acc + y
            l_comp = (t - l_acc) - y
            l_acc = t
        else:
            l_acc += term

        if vh > 1e-150:
            r = df / vh
            g1 += r
            g2 += r * r
        elif pi_hat == 0.0:
            if bj > 700.0:
                g1 = np.inf
                g2 = np.inf
            else:
                r = math.expm1(bj)
                g1 += r
                g2 += r * r
        elif om_pi_hat == 0.0:
            if bj < -700.0:
                g1 = -np.inf
                g2 = np.inf
            else:
                r = -math.expm1(-bj)
                g1 += r
                g2 += r * r
        else:
            r = 1e150 if df > 0.0 else -1e150
            g1 += r
            g2 += 1e300
    return theta_hat, pi_hat, om_pi_hat, l_acc, g1, g2, b_max, b_min, exp_neg_abs


@kernel(overloads=_OVERLOADS["_eval_ell_diff_single"], cache=True, nogil=True)
def _eval_ell_diff_single(log_bayes, exp_neg_abs, pi_hat, om_pi_hat, p, q):
    """Cancellation-free log-likelihood difference ell(p) - ell(pi_hat) at one quadrature probe point."""
    L = log_bayes.shape[0]
    log_p = math.log(p) if p > 0.0 else -np.inf
    log_q = math.log(q) if q > 0.0 else -np.inf
    log_ph = math.log(pi_hat) if pi_hat > 0.0 else -np.inf
    log_qh = math.log(om_pi_hat) if om_pi_hat > 0.0 else -np.inf
    delta = (om_pi_hat - q) if pi_hat > 0.5 else (p - pi_hat)
    acc = 0.0
    for j in range(L):
        bj = log_bayes[j]
        if bj == 0.0:
            continue
        e = exp_neg_abs[j]
        if bj > 0.0:
            sl, sp = 1.0, e
            df = -math.expm1(-bj) if bj < 1e-4 else (1.0 - e)
        else:
            sl, sp = e, 1.0
            df = math.expm1(bj) if bj > -1e-4 else (e - 1.0)
        vh = om_pi_hat * sp + pi_hat * sl
        if vh > 1e-150:
            u = delta * (df / vh)
            if -0.5 < u < 0.5:
                acc += math.log1p(u)
                continue
        v = q * sp + p * sl
        if v > 1e-300 and vh > 1e-300:
            acc += math.log(v / vh)
        else:
            acc += log_add(log_q, log_p + bj) - log_add(log_qh, log_ph + bj)
    return acc


@kernel(overloads=_OVERLOADS["_eval_ell_diff_batch"], cache=True, nogil=True)
def _eval_ell_diff_batch(log_bayes, exp_neg_abs, pi_hat, om_pi_hat, pi_arr, om_pi_arr):
    """Exact cancellation-free ell(pi_m) - ell(pi_hat) across all quadrature nodes in one pass.

    Sites with |delta_max * r_j| <= 0.08 are accumulated into 16 exact moments of r_j (degree-16 Taylor remainder
    <= 0.08^17 / (17 * 0.92) = 1.4e-20 per site, < 5e-15 even summed over 300,000 sites); all remaining sites are
    evaluated inline with exact log1p / log / logaddexp.
    """
    L = log_bayes.shape[0]
    M = pi_arr.shape[0]
    out = np.zeros(M, dtype=np.float64)
    deltas = np.empty(M, dtype=np.float64)
    delta_max = 0.0
    for m in range(M):
        d = (om_pi_hat - om_pi_arr[m]) if pi_hat > 0.5 else (pi_arr[m] - pi_hat)
        deltas[m] = d
        ad = abs(d)
        if ad > delta_max:
            delta_max = ad
    if delta_max == 0.0:
        return out

    order = 16
    r_cut = 0.08 / delta_max
    moments = np.zeros(order, dtype=np.float64)
    m_comp = np.zeros(order, dtype=np.float64)
    log_p = np.empty(M, dtype=np.float64)
    log_q = np.empty(M, dtype=np.float64)
    logs_ready = False
    log_ph = math.log(pi_hat) if pi_hat > 0.0 else -np.inf
    log_qh = math.log(om_pi_hat) if om_pi_hat > 0.0 else -np.inf

    for j in range(L):
        bj = log_bayes[j]
        if bj == 0.0:
            continue
        e = exp_neg_abs[j]
        if bj > 0.0:
            sl, sp = 1.0, e
            df = -math.expm1(-bj) if bj < 1e-4 else (1.0 - e)
        else:
            sl, sp = e, 1.0
            df = math.expm1(bj) if bj > -1e-4 else (e - 1.0)
        vh = om_pi_hat * sp + pi_hat * sl
        if vh > 1e-150:
            r = df / vh
            if abs(r) <= r_cut:
                pw = r
                for k in range(4):
                    y = pw - m_comp[k]
                    t = moments[k] + y
                    m_comp[k] = (t - moments[k]) - y
                    moments[k] = t
                    pw *= r
                for k in range(4, order):
                    moments[k] += pw
                    pw *= r
                continue
        if not logs_ready:
            for m in range(M):
                log_p[m] = math.log(pi_arr[m]) if pi_arr[m] > 0.0 else -np.inf
                log_q[m] = math.log(om_pi_arr[m]) if om_pi_arr[m] > 0.0 else -np.inf
            logs_ready = True
        if vh > 1e-150:
            r = df / vh
            inv_vh = 1.0 / vh
            mb = bj if bj > 0.0 else 0.0
            base_log = mb + math.log(vh)
            for m in range(M):
                u = deltas[m] * r
                if -0.5 < u < 0.5:
                    out[m] += math.log1p(u)
                else:
                    v = om_pi_arr[m] * sp + pi_arr[m] * sl
                    if v > 1e-300:
                        out[m] += math.log(v * inv_vh)
                    else:
                        out[m] += log_add(log_q[m], log_p[m] + bj) - base_log
        else:
            e0 = log_add(log_qh, log_ph + bj)
            for m in range(M):
                out[m] += log_add(log_q[m], log_p[m] + bj) - e0

    for m in range(M):
        d = deltas[m]
        dp = d
        acc = 0.0
        for k in range(order):
            term = moments[k] * dp / float(k + 1)
            if k & 1:
                acc -= term
            else:
                acc += term
            dp *= d
        out[m] += acc
    return out


def _prevalence_and_lbf(log_bayes):
    """Exact MLE prevalence in [0, 1] and parameter-free 1D Jeffreys marginal log Bayes factor.

    Under the Jeffreys Beta(1/2, 1/2) prior on prevalence pi = sin^2(theta), the prior is uniform (2/pi) d(theta) on
    theta in [0, pi/2] with zero endpoint singularity:
        log BF_J = log((2 / pi) * integral_0^{pi/2} exp(ell(sin^2(theta))) d(theta)).
    Integrates via 24-point Gauss-Legendre quadrature over intervals split around the unique mode theta_hat and
    log-graded near 0 and pi/2 whenever an endpoint lies inside the active support.
    """
    lb = np.ascontiguousarray(log_bayes, dtype=np.float64)
    if lb.size == 0:
        return 0.0, 0.0
    if np.isnan(lb).any():
        return float("nan"), float("nan")
    half_pi = 0.5 * math.pi
    quarter_pi = 0.25 * math.pi
    theta_hat, pi_hat, om_pi_hat, l_max, g1, g2, b_max, b_min, exp_neg_abs = _solve_mode_and_prep(
        lb, SITE_ERROR_BISECTIONS,
    )
    if b_max == 0.0 and b_min == 0.0:
        return 0.0, 0.0
    prevalence = 0.0 if pi_hat < SITE_ERROR_PREVALENCE_BOUNDARY else (
        1.0 if om_pi_hat < SITE_ERROR_PREVALENCE_BOUNDARY else float(pi_hat)
    )
    if not math.isfinite(l_max):
        return prevalence, float(l_max)

    s2 = (2.0 / max(g2, 1e-30)) ** 0.25 if math.isfinite(g2) else 1e-15
    if theta_hat == 0.0:
        s1 = 1.0 / math.sqrt(max(-2.0 * g1, 1e-30)) if math.isfinite(g1) else 1e-15
        sigma = min(quarter_pi, s1, s2)
    elif theta_hat == half_pi:
        s1 = 1.0 / math.sqrt(max(2.0 * g1, 1e-30)) if math.isfinite(g1) else 1e-15
        sigma = min(quarter_pi, s1, s2)
    else:
        curv = 4.0 * pi_hat * om_pi_hat * g2
        sigma = min(quarter_pi, 1.0 / math.sqrt(max(curv, 1e-30)), s2) if math.isfinite(curv) else 1e-15
    sigma = max(sigma, 1e-12)

    tail_cut = -55.0
    right_pts = [theta_hat]
    right_hit_boundary = theta_hat == half_pi
    if theta_hat < half_pi:
        step = 1.5 * sigma
        prev = theta_hat
        for _ in range(80):
            nxt = min(half_pi, theta_hat + step)
            if nxt > prev:
                right_pts.append(nxt)
                prev = nxt
                if nxt >= half_pi:
                    right_hit_boundary = True
                    break
                if step >= 9.0 * sigma:
                    phi = max(0.0, half_pi - nxt)
                    s, c = (math.cos(phi), math.sin(phi)) if nxt > quarter_pi else (math.sin(nxt), math.cos(nxt))
                    if _eval_ell_diff_single(lb, exp_neg_abs, pi_hat, om_pi_hat, s * s, c * c) < tail_cut:
                        break
            step *= 2.0

    left_pts = []
    left_hit_boundary = theta_hat == 0.0
    if theta_hat > 0.0:
        step = 1.5 * sigma
        prev = theta_hat
        for _ in range(80):
            nxt = max(0.0, theta_hat - step)
            if nxt < prev:
                left_pts.append(nxt)
                prev = nxt
                if nxt <= 0.0:
                    left_hit_boundary = True
                    break
                if step >= 9.0 * sigma:
                    s, c = math.sin(nxt), math.cos(nxt)
                    if _eval_ell_diff_single(lb, exp_neg_abs, pi_hat, om_pi_hat, s * s, c * c) < tail_cut:
                        break
            step *= 2.0
    left_pts.reverse()
    pts = left_pts + right_pts

    if left_hit_boundary and pts[0] == 0.0 and b_max > 2.0 and len(pts) >= 2:
        bend0 = math.atan(math.exp(-0.5 * min(b_max, 60.0)))
        hi0 = pts[1]
        floor0 = max(bend0 * 0.5, 1e-15) if theta_hat == 0.0 else max(bend0 * 0.5, hi0 * 1e-12, 1e-15)
        if floor0 < hi0 * 0.5:
            extra = []
            cur = hi0 * 0.25 if bend0 < hi0 * 0.5 else min(hi0 * 0.5, bend0)
            while cur > floor0:
                extra.append(cur)
                cur *= 0.25
            if extra:
                pts = [0.0] + list(reversed(extra)) + pts[1:]

    if right_hit_boundary and pts[-1] == half_pi and b_min < -2.0 and len(pts) >= 2:
        bend1 = math.atan(math.exp(0.5 * max(b_min, -60.0)))
        phi_lo = half_pi - pts[-2]
        floor1 = max(bend1 * 0.5, 1e-15) if theta_hat == half_pi else max(bend1 * 0.5, phi_lo * 1e-12, 1e-15)
        if floor1 < phi_lo * 0.5:
            extra = []
            cur = phi_lo * 0.25 if bend1 < phi_lo * 0.5 else min(phi_lo * 0.5, bend1)
            while cur > floor1:
                extra.append(half_pi - cur)
                cur *= 0.25
            if extra:
                pts = pts[:-1] + extra + [half_pi]

    n_sub = len(pts) - 1
    n_gl = _GL_X24.shape[0]
    m_nodes = n_sub * n_gl
    pi_arr = np.empty(m_nodes, dtype=np.float64)
    om_pi_arr = np.empty(m_nodes, dtype=np.float64)
    wt_arr = np.empty(m_nodes, dtype=np.float64)
    idx = 0
    for k in range(n_sub):
        a = pts[k]
        b = pts[k + 1]
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        if a > quarter_pi:
            phi_mid = 0.5 * ((half_pi - b) + (half_pi - a))
            for i in range(n_gl):
                phi = phi_mid - half * _GL_X24[i]
                s, c = math.cos(phi), math.sin(phi)
                pi_arr[idx] = s * s
                om_pi_arr[idx] = c * c
                wt_arr[idx] = half * _GL_W24[i]
                idx += 1
        else:
            for i in range(n_gl):
                th = mid + half * _GL_X24[i]
                s, c = math.sin(th), math.cos(th)
                pi_arr[idx] = s * s
                om_pi_arr[idx] = c * c
                wt_arr[idx] = half * _GL_W24[i]
                idx += 1

    diffs = _eval_ell_diff_batch(lb, exp_neg_abs, pi_hat, om_pi_hat, pi_arr, om_pi_arr)
    peak_diff = float(np.max(diffs))
    integral = float(np.sum(wt_arr * np.exp(diffs - peak_diff)))
    lbf_j = float(l_max + peak_diff + math.log(integral * (2.0 / math.pi)))
    return prevalence, lbf_j


def jeffreys_log_bf(log_bayes) -> float:
    """Exact parameter-free 1D Jeffreys marginal log Bayes factor for a vector of per-site log BFs."""
    return _prevalence_and_lbf(log_bayes)[1]


def fit_site_error(painting, positions, counts, cohort, eligible, read_model, parameters, map_work, miss=None,
                   homozygote_factor=0.0):
    """Score independent site blocks, then fit one prevalence over all supplied kept sites. ``miss`` float64[L]: the
    sites' allele-loss rates on ``positions``' axis (None: 0), under which both hypotheses are scored (the consumer
    applies the channel to the rewritten likelihoods)."""
    error, balance = read_model.error_and_heterozygote()
    inverse = read_model.heterozygote_inverse_concentration
    rates = np.asarray(parameters.site_error_rates)
    n_sites = len(positions)
    log_bayes = np.empty(n_sites)
    probability = np.empty((n_sites, 2))
    mean_rate = np.empty((n_sites, 2))
    blocks = tuple(slice(left, min(left + SITE_ERROR_BATCH, n_sites)) for left in range(0, n_sites, SITE_ERROR_BATCH))
    indexed = sorted(
        (
            (int(comp.panel.positions[0]), int(comp.panel.positions[-1]), idx, comp)
            for idx, comp in enumerate(painting.components)
            if comp.bins.n_bins and len(comp.panel.positions)
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )
    comp_disjoint = all(indexed[i][0] > indexed[i - 1][1] for i in range(1, len(indexed)))
    block_comps = None
    if comp_disjoint:
        comp_starts = [item[0] for item in indexed]
        comp_ends = [item[1] for item in indexed]
        comp_objs = [item[3] for item in indexed]
    else:
        # Single sweep-line pass over ascending block intervals preserving original component index order.
        block_comps = []
        active = []
        cur = 0
        n_comp = len(indexed)
        for block in blocks:
            b_lo = int(positions[block.start])
            b_hi = int(positions[block.stop - 1])
            while cur < n_comp and indexed[cur][0] <= b_hi:
                _, c_end, c_idx, comp = indexed[cur]
                cur += 1
                if c_end >= b_lo:
                    heappush(active, (c_end, c_idx, comp))
            while active and active[0][0] < b_lo:
                heappop(active)
            if len(active) <= 1:
                block_comps.append(tuple(item[2] for item in active))
            else:
                block_comps.append(tuple(item[2] for item in sorted(active, key=lambda item: item[1])))
    miss_arr = None if miss is None else np.asarray(miss)
    n_samples = len(painting.sample_ids)
    elig_arr = np.asarray(eligible, dtype=np.float64)
    redraw_val = float(painting.robustness_epsilon)
    broadcast_cohort = isinstance(cohort, np.ndarray) and cohort.ndim == 3 and cohort.shape[0] == 1 and n_samples > 1
    sample_step = max(1, int(_SITE_ERROR_SAMPLE_CHUNK))

    def score(block):
        pos_b = positions[block]
        if comp_disjoint:
            c_lo = bisect_left(comp_ends, int(pos_b[0]))
            c_hi = bisect_right(comp_starts, int(pos_b[-1]), c_lo)
            comps_b = comp_objs[c_lo:c_hi]
        else:
            assert block_comps is not None
            comps_b = block_comps[block.start // SITE_ERROR_BATCH]
        if n_samples <= sample_step or _project is not _DEFAULT_PROJECT:
            weights_full, redraw_b = _project(painting, pos_b, components=comps_b)
            hits = ()
        else:
            weights_full, redraw_b = None, redraw_val
            hits = _project_hits(painting, pos_b, components=comps_b)
        columns = np.arange(block.start, block.stop, dtype=np.int64)
        miss_b = None if miss_arr is None else miss_arr[block]
        law_shared = dosage_frequencies(gather_laws(cohort, columns, samples=slice(0, 1))) if broadcast_cohort else None
        scores = np.zeros((len(pos_b), 2, len(rates)), dtype=np.float64)
        rd_arr = np.asarray(redraw_b) if (weights_full is not None and not np.isscalar(redraw_b)) else None
        for s0 in range(0, n_samples, sample_step):
            s1 = min(n_samples, s0 + sample_step)
            elig_s = elig_arr[s0:s1]
            if not np.any(elig_s):
                continue
            sl = slice(s0, s1)
            if weights_full is not None:
                w_s = weights_full[sl]
            else:
                w_s = np.zeros((s1 - s0, len(pos_b), 3), dtype=np.float64)
                if hits:
                    _fill_projected_weights(hits, w_s, s0, s1, 0)
            ref_s, alt_s = counts[sl, block].transpose(2, 0, 1)
            law_s = law_shared if law_shared is not None else dosage_frequencies(gather_laws(cohort, columns, samples=sl))
            rd_s = rd_arr[sl] if (rd_arr is not None and rd_arr.ndim >= 2 and rd_arr.shape[0] == n_samples) else redraw_b
            scores += _score(
                ref_s, alt_s, error[sl], balance[sl], inverse, w_s, rd_s, law_s, elig_s, rates,
                painting.allele_misread, miss_b, homozygote_factor,
            )
        norm = logsumexp(scores, axis=(1, 2))
        log_bayes[block] = norm - np.log(2 * len(rates))
        finite_norm = np.isfinite(norm)
        safe_norm = np.where(finite_norm, norm, 0.0)
        conditional = np.where(finite_norm[:, None, None], np.exp(scores - safe_norm[:, None, None]), 0.0)
        mass = conditional.sum(axis=2)
        probability[block] = mass
        mean_rate[block] = np.divide(
            (conditional * rates).sum(axis=2), mass, out=np.zeros_like(mass), where=mass > 0,
        )

    list(map_work(score, blocks))
    pi_hat, gain = _prevalence_and_lbf(log_bayes)
    if not math.isfinite(gain):
        gain = 0.0
    direction = np.full(n_sites, -1, dtype=np.int8)
    rate = np.zeros(n_sites, dtype=np.float64)
    confidence = np.zeros(n_sites, dtype=np.float64)
    p_err = np.zeros((n_sites, 2), dtype=np.float64)
    if n_sites == 0 or not math.isfinite(pi_hat) or pi_hat <= 0.0:
        prevalence = 0.0
        mean_rate[:] = 0.0
    else:
        # Smooth Bayesian model averaging P(H_1 | data) = expit(log BF_J) eliminates the binary gain > 0
        # discontinuity while keeping exact 0.0 on clean contigs where pi_hat == 0 (D10-02).
        w_model = float(expit(gain))
        prevalence = float(w_model * pi_hat)
        with np.errstate(divide="ignore"):
            odds = np.log(pi_hat) - np.log1p(-pi_hat)

        def select(block):
            mass = probability[block] * (w_model * expit(log_bayes[block] + odds))[:, None]
            p_err[block] = mass
            winner = np.argmax(mass, axis=1)
            winning_mass = np.take_along_axis(mass, winner[:, None], axis=1)[:, 0]
            winning_rate = np.take_along_axis(mean_rate[block], winner[:, None], axis=1)[:, 0]
            selected = (winning_mass > parameters.site_error_direction_posterior) & (mass[:, 0] != mass[:, 1])
            direction[block] = np.where(selected, 2 * winner, -1)
            rate[block] = np.where(selected, winning_rate, 0.0)
            confidence[block] = winning_mass

        list(map_work(select, blocks))
    return SiteErrorFit(direction, rate, confidence, prevalence, gain, p_err=p_err, mean_rates=mean_rate)


def adjust_likelihoods(output, counts, columns, direction, rate, error, balance, inverse):
    """In-place update of one sample's selected, covered release sites."""
    covered = (counts > 0).any(axis=1)
    ref, alt = counts[covered].T
    if not len(ref):
        return
    logs = count_log_likelihoods(ref[None], alt[None], np.array([error]), np.array([balance]), inverse)[0]
    effective = error + (1 - 2 * error) * rate[covered]
    homozygote = direction[covered]
    minor = np.where(homozygote == 0, alt, ref)
    major = np.where(homozygote == 0, ref, alt)
    logs[np.arange(len(logs)), homozygote] = hom_log_likelihood(minor, major, effective)
    output[columns[covered]] = np.exp(logs - logsumexp(logs, axis=1, keepdims=True))


def adjust_likelihoods_mixture(
    output, counts, columns, p_err, mean_rates, error, balance, inverse, miss=None, homozygote_factor=0.0
):
    """In-place soft 3-component BMA GL update for one sample's covered release sites (D10-02/D10-03).

    Averages the clean normalized input genotype likelihoods ``gl_clean`` (preserving VCF base-quality GLs and
    already-applied allele-loss attenuation as ``p_err -> 0``) with the float64 log-space count-model error
    components ``H_err0`` and ``H_err2`` (preventing float32 homozygote underflow and applying ``miss_likelihoods``
    when ``miss != 0``):

        ``gl_out = (1 - p0 - p2) * gl_clean + p0 * gl_err0 + p2 * gl_err2``.

    Continuous in ``(p0, p2, h0, h2)`` everywhere (zero discontinuity at ``p0 + p2 = 0`` even when VCF GLs differ
    from ``count_log_likelihoods``), strictly 0/1 REF/ALT swap equivariant, and identical to ``adjust_likelihoods``
    in the hard limit ``p_d -> 1``.
    """
    p0_all = np.clip(p_err[:, 0], 0.0, 1.0)
    p2_all = np.clip(p_err[:, 1], 0.0, 1.0)
    covered = (counts > 0).any(axis=1) & ((p0_all + p2_all) > 1e-12)
    if not np.any(covered):
        return
    cols_c = columns[covered]
    ref, alt = counts[covered].T
    p0 = p0_all[covered]
    p2 = p2_all[covered]
    p_tot = p0 + p2
    over = p_tot > 1.0
    if np.any(over):
        p0 = p0.copy()
        p2 = p2.copy()
        scale = 1.0 / p_tot[over]
        p0[over] *= scale
        p2[over] *= scale
    p_clean = np.maximum(0.0, 1.0 - p0 - p2)
    h0 = mean_rates[covered, 0]
    h2 = mean_rates[covered, 1]

    gl_in = np.asarray(output[cols_c], dtype=np.float64)
    in_sum = gl_in.sum(axis=1, keepdims=True)
    gl_clean = np.divide(gl_in, in_sum, out=np.full_like(gl_in, 1.0 / 3.0), where=in_sum > 0.0)
    gl_out = p_clean[:, None] * gl_clean

    logs_base = count_log_likelihoods(ref[None], alt[None], np.array([error]), np.array([balance]), inverse)[0]
    span = 1.0 - 2.0 * error
    miss_c = None if miss is None else np.asarray(miss[covered], dtype=np.float64)
    has_miss = miss_c is not None and bool(np.any(miss_c != 0.0))

    has0 = p0 > 0.0
    if np.any(has0):
        logs0 = logs_base[has0].copy()
        logs0[:, 0] = hom_log_likelihood(alt[has0], ref[has0], error + span * h0[has0])
        gl0 = np.exp(logs0 - logsumexp(logs0, axis=1, keepdims=True))
        if has_miss:
            m0 = miss_c[has0]
            nz0 = m0 != 0.0
            if np.any(nz0):
                gl0[nz0] = miss_likelihoods(gl0[nz0], m0[nz0], homozygote_factor)
                s0 = gl0[nz0].sum(axis=1, keepdims=True)
                gl0[nz0] = np.divide(gl0[nz0], s0, out=np.full_like(gl0[nz0], 1.0 / 3.0), where=s0 > 0.0)
        gl_out[has0] += p0[has0, None] * gl0

    has2 = p2 > 0.0
    if np.any(has2):
        logs2 = logs_base[has2].copy()
        logs2[:, 2] = hom_log_likelihood(ref[has2], alt[has2], error + span * h2[has2])
        gl2 = np.exp(logs2 - logsumexp(logs2, axis=1, keepdims=True))
        if has_miss:
            m2 = miss_c[has2]
            nz2 = m2 != 0.0
            if np.any(nz2):
                gl2[nz2] = miss_likelihoods(gl2[nz2], m2[nz2], homozygote_factor)
                s2 = gl2[nz2].sum(axis=1, keepdims=True)
                gl2[nz2] = np.divide(gl2[nz2], s2, out=np.full_like(gl2[nz2], 1.0 / 3.0), where=s2 > 0.0)
        gl_out[has2] += p2[has2, None] * gl2

    output[cols_c] = gl_out
