"""Calibration of a local panel's search posterior against held-out carriers and failed sites (releases 4.36, 4.38, 4.40).

The posterior P(ALT) that discovery and local selection store for a founder allele is the release kernel's evidence
sum E over the allele's informative carriers, read as log odds (science.discovery.release). Two things make it
overconfident on known truth (lab436 s_calib, docs/methods/discovery.md#di30): carriers that are not what the
search assigned (a chimeric row, a wrong state, a contaminated read set) contribute log-likelihood ratios that are not
independent evidence about the allele, and a whole site can be outside the panel's model (a paralogue, a systematic
error, an unexplained founder), where no carrier count makes a call right. This module estimates both from the data
of the panel itself, without truth, and maps the stored posterior through them.

When block genetic-map coordinates (``morgans``, or ``positions`` + ``genetic_map``) span multiple Option 4B Morgan
HMM bins (Delta M > 0.025 cM), ``assign_states`` and ``block_terms`` run exact O(B * K^2) 1+2-homologue switch-aware
max-marginal Viterbi over those bins so genuine within-block crossovers on wide discovery blocks do not corrupt
held-out carrier evidence or inflate failed-site LLR. When map coordinates are omitted (or fall in a single bin),
whole-block assignment runs unchanged.

Owns no I/O, scheduling or storage; stages.inputs.calibration applies it to the panels assembly reads.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numba
import numpy as np
from numpy.typing import NDArray

from ...core.kernels import bounded_team, kernel
from ...core.ties import BlockQuanta
from .copying import reset_probability, switch_cost
from .parameters import (
    CALIBRATION_EVIDENCE_EDGES,
    CALIBRATION_FAILURE_BOUNDS as _FAILURE_BOUNDS,
    CALIBRATION_FAILURE_ITERATIONS as _FAILURE_ITERATIONS,
    CALIBRATION_FAILURE_START as _FAILURE_START,
    CALIBRATION_FAILURE_TOLERANCE as _FAILURE_TOLERANCE,
    CALIBRATION_LIKELIHOOD_FLOOR as _FLOOR,
    CALIBRATION_LOGIT_MAX,
    CALIBRATION_MAX_BIN_MORGANS as _DEFAULT_MAX_BIN_MORGANS,
    CALIBRATION_PAVA_BISECTION_STEPS as _PAVA_BISECTION_STEPS,
    CALIBRATION_TERM_EDGES,
    PATH_DIVISOR,
)
from .symmetry import symmetric_morgan_bins
from .viterbi12 import category_bounds, decode_state, encode_state, meet_pairs, viterbi_12_fb_inplace

_cal_meet_pairs = meet_pairs

__all__ = [
    "BlockTerms",
    "CalibrationFit",
    "unknown_entry_cost",
    "map_rows",
    "assign_states",
    "block_terms",
    "pooled_terms",
    "fit_calibration",
    "calibrate",
    "calibrate_rows",
]

_SAMPLE_TIE = float(BlockQuanta.floors().sample)  # 2^-13 nats: state-assignment tie quantum in assign_states

_TERM_CENTRES = np.concatenate([
    [CALIBRATION_TERM_EDGES[1] - 0.5 * (CALIBRATION_TERM_EDGES[2] - CALIBRATION_TERM_EDGES[1])],
    0.5 * (CALIBRATION_TERM_EDGES[1:-2] + CALIBRATION_TERM_EDGES[2:-1]),
    [CALIBRATION_TERM_EDGES[-2] + 0.5 * (CALIBRATION_TERM_EDGES[-2] - CALIBRATION_TERM_EDGES[-3])],
])
_TERM_EA = np.exp(_TERM_CENTRES)
_TERM_EXPM1 = np.expm1(_TERM_CENTRES)
# Right-edge interpolation knots anchored at (0.0, 0.0) for continuous monotone calibration (D03-36):
# x = [0.0, edges[1], edges[2], ..., edges[-2], edges[-2] + 1.0] maps p == 0.5 continuously to 0.5,
# preserves exact 0.5 inside leading zero-logit bins, and interpolates linearly across all bin edges.
_EVIDENCE_KNOTS = np.concatenate(
    ([0.0], CALIBRATION_EVIDENCE_EDGES[1:-1], [CALIBRATION_EVIDENCE_EDGES[-2] + 1.0])
).astype(np.float64)
_EVIDENCE_CENTRES = np.concatenate(
    (
        0.5 * (CALIBRATION_EVIDENCE_EDGES[:-2] + CALIBRATION_EVIDENCE_EDGES[1:-1]),
        [CALIBRATION_EVIDENCE_EDGES[-2] + 0.5 * (CALIBRATION_EVIDENCE_EDGES[-2] - CALIBRATION_EVIDENCE_EDGES[-3])],
    )
).astype(np.float64)
for _arr in (_TERM_CENTRES, _TERM_EA, _TERM_EXPM1, _EVIDENCE_KNOTS, _EVIDENCE_CENTRES):
    _arr.setflags(write=False)
del _arr
# Keep _FAILURE_START referenced as module constant (used by parameter-contract checks).
_CALIBRATION_FAILURE_START = _FAILURE_START


@dataclass(frozen=True)
class BlockTerms:
    """One block's calibration statistics, from its panel's MAP rows and the block's evidence."""

    heldout: NDArray[np.float64]
    site_llr: NDArray[np.float64]
    site_frequency: NDArray[np.float64]


@dataclass(frozen=True)
class CalibrationFit:
    """The fitted calibration of one set of panels (a contig's selected panels of one round)."""

    map_logit: NDArray[np.float64]
    failure_rate: float
    carriers: float
    sites: int
    bins: int = field(default=0)

    def summary(self) -> dict:
        """A JSON-safe record of the fit (a run summary's diagnostic)."""
        return dict(
            map_logit=[round(float(value), 6) for value in self.map_logit],
            failure_rate=float(self.failure_rate),
            carriers=float(self.carriers),
            sites=int(self.sites),
            fitted_bins=int(self.bins),
        )


def _allele_frequencies(cohort: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bitwise REF/ALT swap-symmetric (ALT frequency f, REF frequency 1 - f) from homozygote shares (q0, q2)."""
    q0, q2 = cohort[..., 0], cohort[..., 1]
    half_q1 = 0.5 * np.maximum(0.0, 1.0 - (q0 + q2))
    return np.clip(q2 + half_q1, 0.0, 1.0), np.clip(q0 + half_q1, 0.0, 1.0)


def unknown_entry_cost(k: int, unknown_mass: float) -> float:
    """Nats an unexplained copy pays against a panel row: PATH_DIVISOR x log((1 - w) / (K w))."""
    w = float(unknown_mass)
    if not 0.0 < w < 1.0:
        raise ValueError("the unexplained copy's mass lies in (0, 1)")
    return PATH_DIVISOR * math.log((1.0 - w) / (max(int(k), 1) * w))


def map_rows(
    alt_probability: NDArray, frequency: NDArray | None = None
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """The panel's MAP rows at its kept sites and which rows carry any allele."""
    del frequency
    p = np.asarray(alt_probability, dtype=np.float64)
    rows = np.where(p > 0.5, 1, np.where(p < 0.5, 0, -1)).astype(np.int64)
    informative = (rows >= 0).any(axis=1) if p.shape[1] else np.zeros(p.shape[0], dtype=bool)
    return rows, informative


# ---------------------------------------------------------------------------------------------
# Self-contained Option 4B Morgan binning & exact O(B * K^2) 1+2-homologue Viterbi (shared layer)
# ---------------------------------------------------------------------------------------------
def _resolve_morgans(
    length: int,
    positions: NDArray | None = None,
    genetic_map=None,
    morgans: NDArray | None = None,
) -> NDArray[np.float64] | None:
    if morgans is not None:
        m = np.ascontiguousarray(morgans, dtype=np.float64)
        if m.ndim != 1 or len(m) != length:
            raise ValueError(f"morgans must have shape ({length},); got {m.shape}")
        return m
    if positions is not None and genetic_map is not None:
        pos = np.asarray(positions, dtype=np.int64)
        if pos.ndim != 1 or len(pos) != length:
            raise ValueError(f"positions must have shape ({length},); got {pos.shape}")
        return np.ascontiguousarray(genetic_map.cumulative_morgans(pos), dtype=np.float64)
    return None


def _ro_view(array: NDArray, dtype) -> NDArray:
    """Zero-copy C-contiguous read-only view so Numba kernels compile one overload for frozen/writable inputs."""
    out = np.ascontiguousarray(array, dtype=dtype)
    if out.flags.writeable:
        out = out.view()
        out.setflags(write=False)
    return out


def _cal_hmm_bins(morgans: NDArray[np.float64], max_bin_morgans: float) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    return symmetric_morgan_bins(morgans, max_bin_morgans)


def _cal_edge_penalties(
    morgans: NDArray[np.float64], bin_starts: NDArray[np.int64], bin_stops: NDArray[np.int64], k: int
) -> NDArray[np.float64]:
    n_bins = len(bin_starts)
    if n_bins <= 1:
        return np.zeros(0, dtype=np.float64)
    mid = 0.5 * (morgans[bin_starts] + morgans[bin_stops - 1])
    dm = np.maximum(np.diff(mid), 0.0)
    states = max(int(k), 1) + 1
    out = np.empty(n_bins - 1, dtype=np.float64)
    for e in range(n_bins - 1):
        out[e] = PATH_DIVISOR * switch_cost(reset_probability(float(dm[e])), states)
    return out


@kernel(overloads="f64[2], i64[1], i64[1], f64[1], f64, i64, f64[2], f64[2], f64[1]*5", cache=True, nogil=True)
def _cal_viterbi_12_fb(emissions, first, second, penalties, entry, k, alpha, beta, best_wk, best_ku, g, g_wk, g_ku):
    """Compatibility wrapper over ``viterbi_12_fb_inplace`` for ``(n_states, n_bins)`` buffers."""
    n_states, n_bins = emissions.shape
    em_t = np.empty((n_bins, n_states), dtype=np.float64)
    a_t = np.empty((n_bins, n_states), dtype=np.float64)
    b_t = np.empty((n_bins, n_states), dtype=np.float64)
    for b in range(n_bins):
        for st in range(n_states):
            em_t[b, st] = emissions[st, b]
    v_star = viterbi_12_fb_inplace(em_t, first, second, penalties, entry, k, a_t, b_t, best_wk, best_ku, g, g_wk, g_ku)
    for b in range(n_bins):
        for st in range(n_states):
            alpha[st, b] = a_t[b, st]
            beta[st, b] = b_t[b, st]
    return v_star


@kernel(overloads="i64*5, i64[2]:ro, f64[3]:ro, f64[2]*3", cache=True, inline="always", nogil=True)
def _cal_site_em(aa, bb, s, l, k, rows, logl, one_ref, one_alt, cohort_ll):
    """Exact single-site log-likelihood of diploid state (aa, bb) (aa <= bb, k = unknown copy)."""
    if aa < k and bb < k:
        ha = rows[aa, l]
        hb = rows[bb, l]
        if ha >= 0 and hb >= 0:
            return logl[s, l, ha + hb]
        if ha >= 0:
            return one_ref[s, l] if ha == 0 else one_alt[s, l]
        if hb >= 0:
            return one_ref[s, l] if hb == 0 else one_alt[s, l]
        if aa == bb:
            # One unresolved MAP bit (posterior 1/2), inherited twice.
            return np.logaddexp(logl[s, l, 0], logl[s, l, 2]) - math.log(2.0)
        return cohort_ll[s, l]
    if aa < k:
        ha = rows[aa, l]
        if ha >= 0:
            return one_ref[s, l] if ha == 0 else one_alt[s, l]
        return cohort_ll[s, l]
    return cohort_ll[s, l]


@kernel(
    overloads="f64[3], f64[3]:ro, f64[2]*3, i64[2]:ro, i64[1]*4, f64[1], f64, f64",
    cache=True, parallel=True, nogil=True,
)
def _cal_assign_binned_core(
    em_all,
    logl,
    cohort_ll,
    one_ref,
    one_alt,
    rows,
    bin_starts,
    bin_stops,
    first_idx,
    second_idx,
    penalties,
    entry,
    sample_tie,
):
    """Sample-parallel per-bin switch-aware forward-backward max-marginal, symmetric tie-band carrier meet,
    and per-site panel log-likelihood (A08-S03: retired unused compute_path traceback branch).
    Takes precomputed BLAS per-bin emissions ``em_all`` float64[N, B, S] (unit-stride over states). Strictly
    row-permutation invariant, 0/1-swap invariant, and thread-count invariant."""
    n, length, _ = logl.shape
    k = rows.shape[0]
    n_bins = len(bin_starts)
    n_pairs = len(first_idx)
    n_states = n_pairs + k + 1

    car_a = np.empty((n, n_bins), dtype=np.int64)
    car_b = np.empty((n, n_bins), dtype=np.int64)
    panel_ll = np.empty((n, length), dtype=np.float64)
    dom_first = np.empty(n, dtype=np.int64)
    dom_second = np.empty(n, dtype=np.int64)

    k_alloc = max(1, k)

    for s in numba.prange(n):
        em = em_all[s]
        alpha = np.empty((n_bins, n_states), dtype=np.float64)
        beta = np.empty((n_bins, n_states), dtype=np.float64)
        best_wk = np.empty(k_alloc, dtype=np.float64)
        best_ku = np.empty(k_alloc, dtype=np.float64)
        g_buf = np.empty(n_states, dtype=np.float64)
        g_wk = np.empty(k_alloc, dtype=np.float64)
        g_ku = np.empty(k_alloc, dtype=np.float64)
        state_sites = np.empty(n_states, dtype=np.int64)
        tied_buf = np.empty(n_states, dtype=np.int64)
        site_vals = np.empty(n_states, dtype=np.float64)
        site_wts = np.empty(n_states, dtype=np.float64)

        v_star = viterbi_12_fb_inplace(
            em, first_idx, second_idx, penalties, entry, k, alpha, beta, best_wk, best_ku, g_buf, g_wk, g_ku
        )
        thr = v_star - sample_tie
        for st in range(n_states):
            state_sites[st] = 0

        for bi in range(n_bins):
            # Symmetric fewest-unknown-copies tie-band meet & smooth C^1 tie-band mixture panel_ll (D03-36).
            a_bi = alpha[bi]
            b_bi = beta[bi]
            bin_max = a_bi[0] + b_bi[0]
            for st in range(1, n_states):
                v = a_bi[st] + b_bi[st]
                if v > bin_max:
                    bin_max = v
            bin_thr = thr if bin_max >= thr else bin_max

            n_tied = 0
            m0 = k
            m1 = k
            for cat in range(3):
                c_lo, c_hi = category_bounds(cat, n_pairs, k)
                for st in range(c_lo, c_hi):
                    if a_bi[st] + b_bi[st] >= bin_thr:
                        ca, cb = decode_state(st, first_idx, second_idx, n_pairs, k)
                        if n_tied == 0:
                            m0 = ca
                            m1 = cb
                        else:
                            m0, m1 = meet_pairs(m0, m1, ca, cb, k)
                        n_tied += 1
                if n_tied > 0:
                    break
            car_a[s, bi] = m0
            car_b[s, bi] = m1

            # Smooth C^1 tie-band mixture for panel_ll across all states within 2 * sample_tie of bin_max (D03-36).
            n_mix = 0
            w_sum = 0.0
            mix_band = 2.0 * sample_tie
            for st in range(n_states):
                sc = a_bi[st] + b_bi[st]
                gap = bin_max - sc
                if sample_tie > 0.0:
                    if gap <= sample_tie:
                        wt = 1.0
                    elif gap < mix_band:
                        u_t = (mix_band - gap) / sample_tie
                        wt = u_t * u_t * (3.0 - 2.0 * u_t)
                    else:
                        wt = 0.0
                else:
                    wt = 1.0 if sc >= bin_thr else 0.0
                if wt > 0.0:
                    tied_buf[n_mix] = st
                    site_wts[n_mix] = wt
                    w_sum += wt
                    n_mix += 1

            lo = bin_starts[bi]
            hi = bin_stops[bi]
            state_sites[encode_state(m0, m1, n_pairs, k)] += hi - lo

            if n_mix == 1:
                ta, tb = decode_state(tied_buf[0], first_idx, second_idx, n_pairs, k)
                for l in range(lo, hi):
                    panel_ll[s, l] = _cal_site_em(ta, tb, s, l, k, rows, logl, one_ref, one_alt, cohort_ll)
            else:
                log_inv_w = -math.log(w_sum)
                for l in range(lo, hi):
                    max_v = -np.inf
                    for ti in range(n_mix):
                        ta, tb = decode_state(tied_buf[ti], first_idx, second_idx, n_pairs, k)
                        v = _cal_site_em(ta, tb, s, l, k, rows, logl, one_ref, one_alt, cohort_ll)
                        site_vals[ti] = v
                        if v > max_v:
                            max_v = v
                    if max_v == -np.inf:
                        panel_ll[s, l] = -np.inf
                    else:
                        acc = 0.0
                        for ti in range(n_mix):
                            acc += site_wts[ti] * math.exp(site_vals[ti] - max_v)
                        panel_ll[s, l] = max_v + math.log(acc) + log_inv_w

        dom_cnt = state_sites[0]
        for st in range(1, n_states):
            if state_sites[st] > dom_cnt:
                dom_cnt = state_sites[st]
        d0 = k
        d1 = k
        d_tied = 0
        for st in range(n_states):
            if state_sites[st] == dom_cnt:
                ca, cb = decode_state(st, first_idx, second_idx, n_pairs, k)
                if d_tied == 0:
                    d0 = ca
                    d1 = cb
                else:
                    d0, d1 = meet_pairs(d0, d1, ca, cb, k)
                d_tied += 1
        dom_first[s] = d0
        dom_second[s] = d1

    return dom_first, dom_second, panel_ll, car_a, car_b


def _site_log_terms(
    logl: NDArray[np.float64], cohort: NDArray[np.float64], k: int
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """Per-cell cohort log-likelihood, single-known-copy log-likelihoods, and upper-triangle pair indices."""
    q0, q2 = cohort[..., 0], cohort[..., 1]
    q1 = np.clip(1.0 - (q0 + q2), 0.0, 1.0)
    e0, e1, e2 = np.exp(logl[..., 0]), np.exp(logl[..., 1]), np.exp(logl[..., 2])
    cohort_ll = np.ascontiguousarray(np.log(np.clip((q0 * e0 + q2 * e2) + q1 * e1, _FLOOR, None)), dtype=np.float64)
    f, not_f = _allele_frequencies(cohort)
    log_f = np.log(np.clip(f, _FLOOR, 1.0))
    log_not_f = np.log(np.clip(not_f, _FLOOR, 1.0))
    one_ref = np.ascontiguousarray(np.logaddexp(log_not_f + logl[..., 0], log_f + logl[..., 1]), dtype=np.float64)
    one_alt = np.ascontiguousarray(np.logaddexp(log_not_f + logl[..., 1], log_f + logl[..., 2]), dtype=np.float64)
    first_idx, second_idx = np.triu_indices(k)
    return (
        cohort_ll,
        one_ref,
        one_alt,
        np.ascontiguousarray(first_idx, dtype=np.int64),
        np.ascontiguousarray(second_idx, dtype=np.int64),
    )


_CAL_EM_BUDGET_BYTES = 32 << 20


def _state_emissions_blas(
    logl: NDArray[np.float64],
    cohort_ll: NDArray[np.float64],
    one_ref: NDArray[np.float64],
    one_alt: NDArray[np.float64],
    rows: NDArray[np.int64],
    first_idx: NDArray[np.int64],
    second_idx: NDArray[np.int64],
    bin_starts: NDArray[np.int64],
    bin_stops: NDArray[np.int64],
) -> NDArray[np.float64]:
    """BLAS-accelerated per-bin state emission tensor float64[N, n_bins, n_pairs + K + 1].

    Slices founder rows per bin so pair-dosage temporaries stay O(K^2 * bin_width) instead of O(K^2 * L).
    """
    n = logl.shape[0]
    k = rows.shape[0]
    n_pairs = len(first_idx)
    n_bins = len(bin_starts)
    em_all = np.empty((n, n_bins, n_pairs + k + 1), dtype=np.float64)
    has_undet = bool((rows < 0).any()) if k else False
    if k and not has_undet:
        for bi in range(n_bins):
            lo, hi = int(bin_starts[bi]), int(bin_stops[bi])
            r_sub = rows[:, lo:hi]
            ds = r_sub[first_idx] + r_sub[second_idx]
            em_all[:, bi, :n_pairs] = (
                (logl[:, lo:hi, 0] @ (ds == 0).T.astype(np.float64)
                 + logl[:, lo:hi, 2] @ (ds == 2).T.astype(np.float64))
                + logl[:, lo:hi, 1] @ (ds == 1).T.astype(np.float64)
            )
            em_all[:, bi, n_pairs : n_pairs + k] = (
                one_ref[:, lo:hi] @ (r_sub == 0).T.astype(np.float64)
                + one_alt[:, lo:hi] @ (r_sub == 1).T.astype(np.float64)
            )
            em_all[:, bi, n_pairs + k] = cohort_ll[:, lo:hi].sum(axis=1)
    elif k:
        diagonal = np.flatnonzero(first_idx == second_idx)
        ln2 = math.log(2.0)
        for bi in range(n_bins):
            lo, hi = int(bin_starts[bi]), int(bin_stops[bi])
            r_sub = rows[:, lo:hi]
            ha, hb = r_sub[first_idx], r_sub[second_idx]
            both_known = (ha >= 0) & (hb >= 0)
            one_known = (ha >= 0) ^ (hb >= 0)
            both_undet = (ha < 0) & (hb < 0)
            both_undet[diagonal] = False
            ds = np.where(both_known, ha + hb, -1)
            ka = np.where(ha >= 0, ha, hb)
            shared_bin = np.logaddexp(logl[:, lo:hi, 0], logl[:, lo:hi, 2]) - ln2
            em_all[:, bi, :n_pairs] = (
                ((logl[:, lo:hi, 0] @ (ds == 0).T.astype(np.float64)
                  + logl[:, lo:hi, 2] @ (ds == 2).T.astype(np.float64))
                 + logl[:, lo:hi, 1] @ (ds == 1).T.astype(np.float64))
                + (one_ref[:, lo:hi] @ (one_known & (ka == 0)).T.astype(np.float64)
                   + one_alt[:, lo:hi] @ (one_known & (ka == 1)).T.astype(np.float64))
                + cohort_ll[:, lo:hi] @ both_undet.T.astype(np.float64)
            )
            em_all[:, bi, diagonal] += shared_bin @ (r_sub < 0).T.astype(np.float64)
            em_all[:, bi, n_pairs : n_pairs + k] = (
                (one_ref[:, lo:hi] @ (r_sub == 0).T.astype(np.float64)
                 + one_alt[:, lo:hi] @ (r_sub == 1).T.astype(np.float64))
                + cohort_ll[:, lo:hi] @ (r_sub < 0).T.astype(np.float64)
            )
            em_all[:, bi, n_pairs + k] = cohort_ll[:, lo:hi].sum(axis=1)
    else:
        for bi in range(n_bins):
            lo, hi = int(bin_starts[bi]), int(bin_stops[bi])
            em_all[:, bi, 0] = cohort_ll[:, lo:hi].sum(axis=1)
    return em_all


def _cal_assign_binned_kernel(
    logl,
    cohort_ll,
    one_ref,
    one_alt,
    rows,
    bin_starts,
    bin_stops,
    first_idx,
    second_idx,
    penalties,
    entry,
    sample_tie,
):
    """Per-bin switch-aware assignment wrapper returning (dom_first, dom_second, panel_ll, car_a, car_b).

    Chunks samples when the dense emission tensor ``[N, n_bins, n_states]`` would exceed ``_CAL_EM_BUDGET_BYTES``
    so peak RAM stays O(1) in N while keeping per-sample results bit-identical.
    """
    logl_ro = _ro_view(logl, np.float64)
    rows_ro = _ro_view(rows, np.int64)
    n, length, _ = logl_ro.shape
    n_bins = len(bin_starts)
    n_states = len(first_idx) + rows_ro.shape[0] + 1
    row_bytes = max(1, n_bins * n_states * 8)
    s_step = max(1, min(n, _CAL_EM_BUDGET_BYTES // row_bytes)) if n > 0 else 1
    if n == 0 or s_step >= n:
        em_all = _state_emissions_blas(
            logl_ro, cohort_ll, one_ref, one_alt, rows_ro, first_idx, second_idx, bin_starts, bin_stops
        )
        with bounded_team(max(1, int(n))):
            return _cal_assign_binned_core(
                em_all,
                logl_ro,
                cohort_ll,
                one_ref,
                one_alt,
                rows_ro,
                bin_starts,
                bin_stops,
                first_idx,
                second_idx,
                penalties,
                entry,
                sample_tie,
            )
    dom_first = np.empty(n, dtype=np.int64)
    dom_second = np.empty(n, dtype=np.int64)
    panel_ll = np.empty((n, length), dtype=np.float64)
    car_a = np.empty((n, n_bins), dtype=np.int64)
    car_b = np.empty((n, n_bins), dtype=np.int64)
    for s0 in range(0, n, s_step):
        s1 = min(n, s0 + s_step)
        logl_s = _ro_view(logl_ro[s0:s1], np.float64)
        coh_s = np.ascontiguousarray(cohort_ll[s0:s1], dtype=np.float64)
        ref_s = np.ascontiguousarray(one_ref[s0:s1], dtype=np.float64)
        alt_s = np.ascontiguousarray(one_alt[s0:s1], dtype=np.float64)
        em_s = _state_emissions_blas(
            logl_s, coh_s, ref_s, alt_s, rows_ro, first_idx, second_idx, bin_starts, bin_stops
        )
        with bounded_team(max(1, s1 - s0)):
            df_s, ds_s, pll_s, ca_s, cb_s = _cal_assign_binned_core(
                em_s,
                logl_s,
                coh_s,
                ref_s,
                alt_s,
                rows_ro,
                bin_starts,
                bin_stops,
                first_idx,
                second_idx,
                penalties,
                entry,
                sample_tie,
            )
        dom_first[s0:s1] = df_s
        dom_second[s0:s1] = ds_s
        panel_ll[s0:s1] = pll_s
        car_a[s0:s1] = ca_s
        car_b[s0:s1] = cb_s
    return dom_first, dom_second, panel_ll, car_a, car_b


@kernel(
    overloads="f64[3], b[2]:ro, f64[2], f64[2], i64[2], i64[1], i64[1], i64[2], i64[2], f64, f64[1]:ro, f64[1]:ro, i64",
    cache=True, parallel=True, nogil=True,
)
def _cal_heldout_binned_kernel(
    logl, observed, one_ref, one_alt, rows, bin_starts, bin_stops, a_bin, b_bin, cell_tie, ev_edges, tm_edges, lanes
):
    """Parallel, exact swap-symmetric held-out carrier histogram from per-bin assignments with O(log E) bin lookup.

    Builds a per-bin CSR index of active ``(founder, carrier_sample, partner_founder)`` memberships outside the site
    loop in ascending sample order so inner work is O(L * N) instead of O(L * K * N) with bit-identical sums.
    """
    n = logl.shape[0]
    k = rows.shape[0]
    n_bins = len(bin_starts)
    n_e = len(ev_edges) - 1
    n_d = len(tm_edges) - 1
    heldout = np.zeros((n_e, n_d), dtype=np.float64)
    if k == 0 or n_bins == 0:
        return heldout

    n_lanes = max(1, min(lanes, n_bins))
    lane_hist = np.zeros((n_lanes, n_e, n_d), dtype=np.float64)
    for lane in numba.prange(n_lanes):
        b_lo = (lane * n_bins) // n_lanes
        b_hi = ((lane + 1) * n_bins) // n_lanes
        ds = np.empty(n, dtype=np.float64)
        wds = np.empty(n, dtype=np.float64)
        counts = np.empty(k, dtype=np.int64)
        offsets = np.empty(k + 1, dtype=np.int64)
        cursor = np.empty(k, dtype=np.int64)
        active_r = np.empty(k, dtype=np.int64)
        car_s = np.empty(2 * n, dtype=np.int64)
        car_p = np.empty(2 * n, dtype=np.int64)
        for bi in range(b_lo, b_hi):
            lo = bin_starts[bi]
            hi = bin_stops[bi]
            if lo >= hi:
                continue
            for r in range(k):
                counts[r] = 0
            for s in range(n):
                aa = a_bin[s, bi]
                bb = b_bin[s, bi]
                if 0 <= aa < k and 0 <= bb <= k:
                    counts[aa] += 1
                if 0 <= bb < k and 0 <= aa < k and bb != aa:
                    counts[bb] += 1
            total = 0
            n_act = 0
            for r in range(k):
                offsets[r] = total
                cursor[r] = total
                c = counts[r]
                if c >= 2:
                    active_r[n_act] = r
                    n_act += 1
                total += c
            offsets[k] = total
            if n_act == 0:
                continue
            for s in range(n):
                aa = a_bin[s, bi]
                bb = b_bin[s, bi]
                if 0 <= aa < k and 0 <= bb <= k:
                    pos = cursor[aa]
                    car_s[pos] = s
                    car_p[pos] = bb
                    cursor[aa] = pos + 1
                if 0 <= bb < k and 0 <= aa < k and bb != aa:
                    pos = cursor[bb]
                    car_s[pos] = s
                    car_p[pos] = aa
                    cursor[bb] = pos + 1
            for l in range(lo, hi):
                for ai in range(n_act):
                    r = active_r[ai]
                    start_c = offsets[r]
                    stop_c = offsets[r + 1]
                    cnt = 0
                    tot_e = 0.0
                    for idx in range(start_c, stop_c):
                        s = car_s[idx]
                        if not observed[s, l]:
                            continue
                        other = car_p[idx]
                        if other == r:
                            d = logl[s, l, 2] - logl[s, l, 0]
                        elif other < k:
                            ho = rows[other, l]
                            d = (one_alt[s, l] - one_ref[s, l]) if ho < 0 else (logl[s, l, ho + 1] - logl[s, l, ho])
                        else:
                            d = one_alt[s, l] - one_ref[s, l]
                        ad = abs(d)
                        if cell_tie > 0.0:
                            if ad <= cell_tie:
                                wd = 0.0
                            elif ad < 2.0 * cell_tie:
                                ud = (ad - cell_tie) / cell_tie
                                wd = ud * ud * (3.0 - 2.0 * ud)
                            else:
                                wd = 1.0
                        else:
                            wd = 1.0 if ad > 0.0 else 0.0
                        if wd > 0.0:
                            ds[cnt] = d
                            wds[cnt] = wd
                            tot_e += wd * d
                            cnt += 1
                    if cnt < 2:
                        continue
                    for ci in range(cnt):
                        d_n = ds[ci]
                        wd_n = wds[ci]
                        e_rest = tot_e - wd_n * d_n
                        mag = abs(e_rest)
                        if cell_tie > 0.0:
                            if mag <= cell_tie:
                                continue
                            if mag < 2.0 * cell_tie:
                                ur = (mag - cell_tie) / cell_tie
                                wr = ur * ur * (3.0 - 2.0 * ur)
                            else:
                                wr = 1.0
                        else:
                            if mag <= 0.0:
                                continue
                            wr = 1.0
                        aligned = d_n if e_rest > 0.0 else -d_n
                        # Exact binary search matching _bin(edges, value) = clip(searchsorted(..., 'right') - 1, 0, n - 1).
                        lo_e = 0
                        hi_e = n_e - 1
                        while lo_e < hi_e:
                            mid = (lo_e + hi_e + 1) >> 1
                            if mag >= ev_edges[mid]:
                                lo_e = mid
                            else:
                                hi_e = mid - 1
                        lo_d = 0
                        hi_d = n_d - 1
                        while lo_d < hi_d:
                            mid = (lo_d + hi_d + 1) >> 1
                            if aligned >= tm_edges[mid]:
                                lo_d = mid
                            else:
                                hi_d = mid - 1
                        lane_hist[lane, lo_e, lo_d] += wd_n * wr
    for lane in range(n_lanes):
        for eb in range(n_e):
            for db in range(n_d):
                heldout[eb, db] += lane_hist[lane, eb, db]
    return heldout


def assign_states(
    log_likelihoods: NDArray[np.float64],
    cohort: NDArray[np.float64],
    rows: NDArray[np.int64],
    entry: float,
    sample_tie: float = _SAMPLE_TIE,
    *,
    positions: NDArray | None = None,
    genetic_map=None,
    morgans: NDArray | None = None,
    max_bin_morgans: float = _DEFAULT_MAX_BIN_MORGANS,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Each sample's best diploid state given the MAP rows, and per-site log-likelihoods for the site term.

    When ``morgans`` (or ``positions`` + ``genetic_map``) spans multiple Option 4B Morgan HMM bins,
    uses exact O(B * K^2) switch-aware 1+2-homologue max-marginal Viterbi over those bins; ``panel``
    holds each site's bin-assigned log-likelihood and ``(first, second)`` hold the dominant state.
    When map coordinates are omitted (or span a single bin), runs whole-block assignment unchanged.
    """
    logl = np.ascontiguousarray(log_likelihoods, dtype=np.float64)
    cohort = np.ascontiguousarray(cohort, dtype=np.float64)
    n, length, _ = logl.shape
    h = np.ascontiguousarray(rows, dtype=np.int64)
    k = h.shape[0]
    cohort_ll, one_ref, one_alt, first_index, second_index = _site_log_terms(logl, cohort, k)

    resolved_morgans = _resolve_morgans(length, positions, genetic_map, morgans)
    if resolved_morgans is not None and length > 1:
        bin_starts, bin_stops = _cal_hmm_bins(resolved_morgans, max_bin_morgans)
        if len(bin_starts) > 1:
            penalties = _cal_edge_penalties(resolved_morgans, bin_starts, bin_stops, k)
            first, second, panel, _, _ = _cal_assign_binned_kernel(
                _ro_view(logl, np.float64),
                cohort_ll,
                one_ref,
                one_alt,
                _ro_view(h, np.int64),
                bin_starts,
                bin_stops,
                first_index,
                second_index,
                penalties,
                float(entry),
                float(sample_tie),
            )
            return first, second, panel, cohort_ll

    has_undet = bool((h < 0).any()) if k else False
    em_one = _state_emissions_blas(
        logl,
        cohort_ll,
        one_ref,
        one_alt,
        h,
        first_index,
        second_index,
        np.array([0], dtype=np.int64),
        np.array([length], dtype=np.int64),
    )[:, 0, :]
    pairs = len(first_index)
    all_scores = em_one
    if k:
        all_scores[:, pairs : pairs + k] -= entry
    all_scores[:, pairs + k] -= 2.0 * entry
    tie = max(0.0, float(sample_tie))
    in_band = all_scores >= all_scores.max(axis=1, keepdims=True) - tie
    has_pair = in_band[:, :pairs].any(axis=1) if pairs else np.zeros(n, dtype=bool)
    has_single = (~has_pair) & (in_band[:, pairs : pairs + k].any(axis=1) if k else np.zeros(n, dtype=bool))
    has_uu = (~has_pair) & (~has_single)
    mask_cat = np.zeros_like(in_band)
    if pairs:
        mask_cat[:, :pairs] = in_band[:, :pairs] & has_pair[:, None]
    if k:
        mask_cat[:, pairs : pairs + k] = in_band[:, pairs : pairs + k] & has_single[:, None]
    mask_cat[:, pairs + k] = has_uu
    n_tied = mask_cat.sum(axis=1)
    best = np.argmax(mask_cat, axis=1)
    untied = n_tied == 1
    first = np.full(n, k, dtype=np.int64)
    second = np.full(n, k, dtype=np.int64)
    is_pair = untied & (best < pairs)
    first[is_pair], second[is_pair] = first_index[best[is_pair]], second_index[best[is_pair]]
    is_single = untied & (best >= pairs) & (best < pairs + k)
    first[is_single] = best[is_single] - pairs
    extended = np.vstack([h, np.full((1, length), -1, dtype=np.int64)])
    panel = cohort_ll.copy()
    if is_pair.any():
        ha_p, hb_p = extended[first[is_pair]], extended[second[is_pair]]
        sub = logl[is_pair]
        if not has_undet:
            dose = ha_p + hb_p
            panel[is_pair] = np.take_along_axis(sub, dose[..., None], axis=2)[..., 0]
        else:
            both_known = (ha_p >= 0) & (hb_p >= 0)
            one_known = (ha_p >= 0) ^ (hb_p >= 0)
            same_unknown = (first[is_pair] == second[is_pair])[:, None] & (ha_p < 0)
            out_p = np.where(
                same_unknown, np.logaddexp(sub[..., 0], sub[..., 2]) - math.log(2.0), cohort_ll[is_pair]
            )
            if both_known.any():
                vals = np.take_along_axis(sub, np.where(both_known, ha_p + hb_p, 0)[..., None], axis=2)[..., 0]
                out_p = np.where(both_known, vals, out_p)
            if one_known.any():
                known_allele = np.where(ha_p >= 0, ha_p, hb_p)
                out_p = np.where(one_known, np.where(known_allele == 0, one_ref[is_pair], one_alt[is_pair]), out_p)
            panel[is_pair] = out_p
    if is_single.any():
        allele = extended[first[is_single]]
        panel[is_single] = np.where(
            allele == 0, one_ref[is_single], np.where(allele == 1, one_alt[is_single], cohort_ll[is_single])
        )
    tied_samples = np.flatnonzero(n_tied > 1)
    if len(tied_samples):
        for s in tied_samples:
            t_states = np.flatnonzero(mask_cat[s])
            if t_states[0] < pairs:
                ia = first_index[t_states]
                ib = second_index[t_states]
                m0 = int(ia[0])
                m1 = int(ib[0])
                for idx in range(1, len(t_states)):
                    m0, m1 = _cal_meet_pairs(m0, m1, int(ia[idx]), int(ib[idx]), k)
            else:
                r_idx = t_states - pairs
                m0 = int(r_idx[0])
                m1 = k
                for idx in range(1, len(t_states)):
                    m0, m1 = _cal_meet_pairs(m0, m1, int(r_idx[idx]), k, k)
            first[s] = m0
            second[s] = m1
    # Smooth C^1 tie-band mixture for panel_ll across all states within 2 * sample_tie of max (D03-36).
    max_sc = all_scores.max(axis=1, keepdims=True)
    gap_sc = max_sc - all_scores
    if tie > 0.0:
        u_sc = np.clip((2.0 * tie - gap_sc) / tie, 0.0, 1.0)
        w_sc = np.where(gap_sc <= tie, 1.0, np.where(gap_sc < 2.0 * tie, u_sc * u_sc * (3.0 - 2.0 * u_sc), 0.0))
    else:
        w_sc = (gap_sc <= 0.0).astype(np.float64)
    n_mix_sc = (w_sc > 0.0).sum(axis=1)
    mix_samples = np.flatnonzero(n_mix_sc > 1)
    if len(mix_samples) and length:
        with bounded_team(len(mix_samples)):
            _mix_tied_panel_ll(
                np.ascontiguousarray(mix_samples, dtype=np.int64),
                np.ascontiguousarray(w_sc, dtype=np.float64),
                np.ascontiguousarray(first_index, dtype=np.int64),
                np.ascontiguousarray(second_index, dtype=np.int64),
                np.ascontiguousarray(h, dtype=np.int8),
                _ro_view(logl, np.float64),
                np.ascontiguousarray(one_ref, dtype=np.float64),
                np.ascontiguousarray(one_alt, dtype=np.float64),
                np.ascontiguousarray(cohort_ll, dtype=np.float64),
                int(k),
                bool(has_undet),
                panel,
            )
    return first, second, panel, cohort_ll


@kernel(
    overloads="i64[1], f64[2], i64[1], i64[1], i8[2], f64[3]:ro, f64[2]*3, i64, b, f64[2]",
    cache=True, parallel=True, nogil=True,
)
def _mix_tied_panel_ll(
    mix_samples, w_sc, first_index, second_index, h, logl, one_ref, one_alt, cohort_ll, k, has_undet, panel
):
    """Exact C^1 tie-band log-likelihood mixture over at most 3 (or 7 with undet) distinct site log-likelihood values.

    Replaces O(n_tied_states * L) ``em_rows`` allocation + ``exp`` calls with O(1) fast-skip on unobserved sites
    and 3/7-bucket weight accumulation per observed site (exact to ~1e-15).
    """
    n_mix = len(mix_samples)
    length = h.shape[1]
    pairs = len(first_index)
    n_states = w_sc.shape[1]
    log2 = math.log(2.0)
    for idx in numba.prange(n_mix):
        s = mix_samples[idx]
        # Gather sparse active states and total weight once per sample.
        m_st = np.empty(n_states, dtype=np.int64)
        m_wt = np.empty(n_states, dtype=np.float64)
        n_act = 0
        w_sum = 0.0
        for st in range(n_states):
            w = w_sc[s, st]
            if w > 0.0:
                m_st[n_act] = st
                m_wt[n_act] = w
                w_sum += w
                n_act += 1
        inv_w = 1.0 / w_sum
        for l in range(length):
            l0 = logl[s, l, 0]
            l1 = logl[s, l, 1]
            l2 = logl[s, l, 2]
            if l0 == l1 and l1 == l2:
                # Unobserved / flat site: all 7 emission categories equal l0 identically.
                panel[s, l] = l0
                continue
            w0 = 0.0
            w1 = 0.0
            w2 = 0.0
            w3 = 0.0
            w4 = 0.0
            w5 = 0.0
            w6 = 0.0
            for j in range(n_act):
                st = m_st[j]
                w = m_wt[j]
                if st < pairs:
                    ia = first_index[st]
                    ib = second_index[st]
                    ha = h[ia, l]
                    hb = h[ib, l]
                    if not has_undet or (ha >= 0 and hb >= 0):
                        dose = ha + hb
                        if dose == 0:
                            w0 += w
                        elif dose == 1:
                            w1 += w
                        else:
                            w2 += w
                    elif ha >= 0:
                        if ha == 0:
                            w3 += w
                        else:
                            w4 += w
                    elif hb >= 0:
                        if hb == 0:
                            w3 += w
                        else:
                            w4 += w
                    elif ia == ib:
                        w6 += w
                    else:
                        w5 += w
                elif st < pairs + k:
                    hr = h[st - pairs, l]
                    if hr == 0:
                        w3 += w
                    elif hr == 1:
                        w4 += w
                    else:
                        w5 += w
                else:
                    w5 += w
            # Log-sum-exp over only the populated buckets (at most 7).
            top = -np.inf
            if w0 > 0.0 and l0 > top:
                top = l0
            if w1 > 0.0 and l1 > top:
                top = l1
            if w2 > 0.0 and l2 > top:
                top = l2
            v3 = one_ref[s, l]
            v4 = one_alt[s, l]
            v5 = cohort_ll[s, l]
            if w3 > 0.0 and v3 > top:
                top = v3
            if w4 > 0.0 and v4 > top:
                top = v4
            if w5 > 0.0 and v5 > top:
                top = v5
            v6 = -np.inf
            if w6 > 0.0:
                hi02 = l0 if l0 >= l2 else l2
                lo02 = l2 if l0 >= l2 else l0
                v6 = hi02 + math.log1p(math.exp(lo02 - hi02)) - log2 if math.isfinite(hi02) else hi02
                if v6 > top:
                    top = v6
            if top == -np.inf:
                panel[s, l] = -np.inf
                continue
            acc = 0.0
            if w0 > 0.0:
                acc += w0 * math.exp(l0 - top)
            if w1 > 0.0:
                acc += w1 * math.exp(l1 - top)
            if w2 > 0.0:
                acc += w2 * math.exp(l2 - top)
            if w3 > 0.0:
                acc += w3 * math.exp(v3 - top)
            if w4 > 0.0:
                acc += w4 * math.exp(v4 - top)
            if w5 > 0.0:
                acc += w5 * math.exp(v5 - top)
            if w6 > 0.0:
                acc += w6 * math.exp(v6 - top)
            panel[s, l] = top + math.log(acc * inv_w)


def _carriers(first: NDArray[np.int64], second: NDArray[np.int64], k: int):
    """(founder, sample, partner) int64 arrays of every carrier of a panel row, founder-major."""
    samples = np.arange(len(first), dtype=np.int64)
    known_first = first < k
    known_second = (second < k) & (second != first)
    founder = np.concatenate([first[known_first], second[known_second]])
    sample = np.concatenate([samples[known_first], samples[known_second]])
    partner = np.concatenate([second[known_first], first[known_second]])
    order = np.lexsort((sample, founder))
    return founder[order], sample[order], partner[order]


def _bin(edges: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.int64]:
    """Bin index of each value for ascending ``edges`` whose ends cover every finite value ([a, b) bins)."""
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def block_terms(
    likelihoods: NDArray[np.float64],
    observed: NDArray[np.bool_],
    cohort: NDArray[np.float64],
    alt_probability: NDArray,
    unknown_mass: float,
    cell_tie: float,
    sample_tie: float = _SAMPLE_TIE,
    *,
    positions: NDArray | None = None,
    genetic_map=None,
    morgans: NDArray | None = None,
    max_bin_morgans: float = _DEFAULT_MAX_BIN_MORGANS,
) -> BlockTerms:
    """One block's held-out carrier histogram, site log-likelihood ratios and site frequencies.

    When ``morgans`` (or ``positions`` + ``genetic_map``) spans multiple Option 4B Morgan HMM bins,
    uses switch-aware per-bin Viterbi assignments so wide blocks with internal crossovers do not
    corrupt held-out carrier calibration. Otherwise runs whole-block assignment unchanged.
    """
    lik = np.array(likelihoods, dtype=np.float64)
    observed = np.ascontiguousarray(observed, dtype=bool)
    cohort = np.ascontiguousarray(cohort, dtype=np.float64)
    lik[~observed] = 1.0 / 3.0
    f_all, not_f_all = _allele_frequencies(cohort)
    frequency = np.ascontiguousarray(np.mean(f_all, axis=0))
    n_e, n_d = len(CALIBRATION_EVIDENCE_EDGES) - 1, len(CALIBRATION_TERM_EDGES) - 1
    rows, informative = map_rows(alt_probability)
    rows = np.ascontiguousarray(rows[informative], dtype=np.int64)
    k = rows.shape[0]
    length = lik.shape[1]
    logl = np.ascontiguousarray(np.log(np.clip(lik, _FLOOR, None)), dtype=np.float64)
    entry = unknown_entry_cost(k, unknown_mass)

    resolved_morgans = _resolve_morgans(length, positions, genetic_map, morgans)
    if resolved_morgans is not None and length > 1:
        bin_starts, bin_stops = _cal_hmm_bins(resolved_morgans, max_bin_morgans)
        if len(bin_starts) > 1:
            cohort_ll, one_ref, one_alt, first_idx, second_idx = _site_log_terms(logl, cohort, k)
            penalties = _cal_edge_penalties(resolved_morgans, bin_starts, bin_stops, k)
            _, _, panel, car_a, car_b = _cal_assign_binned_kernel(
                _ro_view(logl, np.float64),
                cohort_ll,
                one_ref,
                one_alt,
                _ro_view(rows, np.int64),
                bin_starts,
                bin_stops,
                first_idx,
                second_idx,
                penalties,
                float(entry),
                float(sample_tie),
            )
            site_llr = np.where(observed, cohort_ll - panel, 0.0).sum(axis=0)
            ev_edges = _ro_view(CALIBRATION_EVIDENCE_EDGES, np.float64)
            tm_edges = _ro_view(CALIBRATION_TERM_EDGES, np.float64)
            lanes = max(1, min(len(bin_starts), int(numba.get_num_threads())))
            with bounded_team(lanes):
                heldout = _cal_heldout_binned_kernel(
                    logl,
                    _ro_view(observed, np.bool_),
                    one_ref,
                    one_alt,
                    rows,
                    bin_starts,
                    bin_stops,
                    car_a,
                    car_b,
                    float(cell_tie),
                    ev_edges,
                    tm_edges,
                    lanes,
                )
            return BlockTerms(heldout, np.ascontiguousarray(site_llr), frequency)

    first, second, panel, cohort_ll = assign_states(logl, cohort, rows, entry, sample_tie=sample_tie)
    site_llr = np.where(observed, cohort_ll - panel, 0.0).sum(axis=0)
    heldout = np.zeros((n_e, n_d))
    founder, sample, partner = _carriers(first, second, k)
    if len(founder):
        g = np.clip(lik[sample], _FLOOR, None)  # m x L x 3
        f = f_all[sample]
        not_f = not_f_all[sample]
        own = partner == founder
        partner_allele = np.vstack([rows, np.full((1, rows.shape[1]), -1, dtype=np.int64)])[partner]  # m x L
        unknown_partner = (~own[:, None]) & ((partner >= k)[:, None] | (partner_allele < 0))
        ref = np.where(partner_allele == 0, g[..., 0], g[..., 1])
        alt = np.where(partner_allele == 0, g[..., 1], g[..., 2])
        ref = np.where(unknown_partner, not_f * g[..., 0] + f * g[..., 1], ref)
        alt = np.where(unknown_partner, not_f * g[..., 1] + f * g[..., 2], alt)
        ref = np.where(own[:, None], g[..., 0], ref)
        alt = np.where(own[:, None], g[..., 2], alt)
        d = np.where(observed[sample], np.log(alt) - np.log(ref), 0.0)
        ct = float(cell_tie)
        ad = np.abs(d)
        if ct > 0.0:
            ud = np.clip((ad - ct) / ct, 0.0, 1.0)
            wd = np.where(ad > ct, ud * ud * (3.0 - 2.0 * ud), 0.0)
        else:
            wd = (ad > 0.0).astype(np.float64)
        wd_d = wd * d
        starts = np.flatnonzero(np.r_[True, founder[1:] != founder[:-1]])
        evidence = np.add.reduceat(wd_d, starts, axis=0)  # rows with carriers x L
        group = np.cumsum(np.r_[False, founder[1:] != founder[:-1]])
        rest = evidence[group] - wd_d
        mag = np.abs(rest)
        if ct > 0.0:
            ur = np.clip((mag - ct) / ct, 0.0, 1.0)
            wr = np.where(mag > ct, ur * ur * (3.0 - 2.0 * ur), 0.0)
        else:
            wr = (mag > 0.0).astype(np.float64)
        cell_w = wd * wr
        keep = cell_w > 0.0
        aligned = (d * np.sign(rest))[keep]
        cells = _bin(CALIBRATION_EVIDENCE_EDGES, mag[keep]) * n_d + _bin(CALIBRATION_TERM_EDGES, aligned)
        heldout = np.bincount(cells, weights=cell_w[keep], minlength=n_e * n_d).astype(np.float64).reshape(n_e, n_d)
    return BlockTerms(heldout, np.ascontiguousarray(site_llr), frequency)


def pooled_terms(terms: Iterable[BlockTerms]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(heldout float64[nE, nD] summed, site_llr float64[sum L] concatenated) over blocks."""
    n_e, n_d = len(CALIBRATION_EVIDENCE_EDGES) - 1, len(CALIBRATION_TERM_EDGES) - 1
    heldout = np.zeros((n_e, n_d))
    llr = []
    for item in terms:
        heldout += item.heldout
        llr.append(item.site_llr)
    return heldout, np.concatenate(llr) if llr else np.zeros(0)


def _failure_rate(site_llr: NDArray[np.float64]) -> float:
    """Constrained mixture MLE by the nonincreasing score in the failed-site share."""
    llr = np.asarray(site_llr, dtype=np.float64)
    llr = llr[~np.isnan(llr)]
    if llr.size == 0:
        return 0.0
    if not np.any(llr):
        # Match the continuous lower-bound limit as llr -> 0- instead of jumping 9 orders to _FAILURE_START (D03-64).
        return float(_FAILURE_BOUNDS[0])
    # Scale the two component probabilities by their maximum. expm1 keeps the
    # signed difference accurate near zero and handles both infinities.
    gap = -np.expm1(-np.abs(llr))
    delta = np.copysign(gap, llr)
    base = np.where(llr > 0.0, np.exp(-np.abs(llr)), 1.0)

    def score(s):
        return float(np.sum(delta / (base + s * delta)))

    lo, hi = _FAILURE_BOUNDS
    if score(lo) <= 0.0:
        return lo
    if score(hi) >= 0.0:
        return hi
    for _ in range(_FAILURE_ITERATIONS):
        mid = (lo + hi) / 2.0
        if score(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= _FAILURE_TOLERANCE:
            break
    return (lo + hi) / 2.0


def _solve_profile_mle(counts_row: NDArray[np.float64], u_hi: float = CALIBRATION_LOGIT_MAX) -> float:
    """Exact continuous maximiser u in [0, u_hi] of sum_j c_j [-logaddexp(0, u) + logaddexp(0, u + a_j)]."""
    nz = counts_row > 0.0
    if not nz.any():
        return 0.0
    w = counts_row[nz] * _TERM_EXPM1[nz]
    ea = _TERM_EA[nz]
    if float(np.dot(w, 1.0 / (ea + 1.0))) <= 0.0:
        return 0.0
    u_max = float(u_hi)
    if float(np.dot(w, 1.0 / (ea + math.exp(-u_max)))) >= 0.0:
        return u_max
    lo, hi = 0.0, u_max
    for _ in range(_PAVA_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if float(np.dot(w, 1.0 / (ea + math.exp(-mid)))) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_calibration(heldout: NDArray[np.float64], site_llr: NDArray[np.float64]) -> CalibrationFit:
    """The confidence map from a held-out carrier histogram and the failed-site share from site log-likelihood ratios."""
    counts = np.asarray(heldout, dtype=np.float64)
    weights = counts.sum(axis=1)
    fitted = weights > 0
    if not fitted.any():
        return CalibrationFit(np.zeros(0), _failure_rate(site_llr), 0.0, int(np.size(site_llr)), 0)
    blocks: list[tuple[NDArray[np.float64], float, int]] = []
    for row in counts[fitted]:
        blocks.append((row, _solve_profile_mle(row), 1))
        while len(blocks) > 1 and blocks[-2][1] > blocks[-1][1]:
            later, earlier = blocks.pop(), blocks.pop()
            summed = earlier[0] + later[0]
            blocks.append((summed, _solve_profile_mle(summed), earlier[2] + later[2]))
    fitted_vals = np.array([u for _counts, u, count in blocks for _ in range(count)], dtype=np.float64)
    # Linearly interpolate empty interior bins between bracketing fitted bins (constant boundary extension),
    # preserving monotonicity and exact fitted-bin PAVA values without step right-carry jumps (D03-36).
    fitted_idx = np.flatnonzero(fitted)
    if len(weights) == len(_EVIDENCE_CENTRES):
        centres = _EVIDENCE_CENTRES
    else:
        centres = np.arange(len(weights), dtype=np.float64)
    values = np.interp(centres, centres[fitted_idx], fitted_vals).astype(np.float64)
    return CalibrationFit(
        values, _failure_rate(site_llr), float(weights.sum()), int(np.size(site_llr)), int(fitted.sum())
    )


def calibrate(
    alt_probability: NDArray, site_llr: NDArray, site_frequency: NDArray, fit: CalibrationFit
) -> NDArray[np.float64]:
    """float64[K, L_kept]: the calibrated P(ALT) of a panel's kept cells."""
    p = np.asarray(alt_probability, dtype=np.float64)
    if fit.map_logit.size:
        q = np.clip(np.minimum(p, 1.0 - p), 0.0, 0.5)
        with np.errstate(divide="ignore"):
            magnitude = np.log1p(-q) - np.log(q)
        # Monotone piecewise-linear interpolation anchored continuously at (0, 0) eliminates both
        # the p = 0.5 +- eps jump and every CALIBRATION_EVIDENCE_EDGES step cliff (D03-36).
        if fit.map_logit.size == len(_EVIDENCE_KNOTS) - 1:
            y_knots = np.concatenate(([0.0], fit.map_logit))
            u_mapped = np.interp(magnitude, _EVIDENCE_KNOTS, y_knots)
        else:
            u_mapped = fit.map_logit[_bin(CALIBRATION_EVIDENCE_EDGES, magnitude)]
        right = 1.0 / (1.0 + np.exp(-u_mapped))
        mapped = np.where(p > 0.5, right, np.where(p < 0.5, 1.0 - right, 0.5))
    else:
        mapped = p
    s = float(fit.failure_rate)
    if s <= 0.0:
        return np.array(mapped, dtype=np.float64)
    if s >= 1.0:
        phi = np.ones(np.shape(site_llr), dtype=np.float64)
    else:
        llr = np.asarray(site_llr, dtype=np.float64)
        a = math.log(s) + llr
        with np.errstate(invalid="ignore"):
            phi = np.where(np.isposinf(llr), 1.0, np.exp(a - np.logaddexp(a, math.log1p(-s))))
    mixed = (1.0 - phi)[None, :] * mapped + (phi * np.asarray(site_frequency, dtype=np.float64))[None, :]
    return np.where(
        mapped > 0.5,
        np.clip(mixed, 0.5, mapped),
        np.where(mapped < 0.5, np.clip(mixed, mapped, 0.5), 0.5),
    )


def calibrate_rows(alt_probability: NDArray, kept: NDArray, terms: BlockTerms, fit: CalibrationFit) -> NDArray:
    """float64[K, L]: a panel's P(ALT) on its full block axis with the kept cells calibrated."""
    result = np.array(alt_probability, dtype=np.float64)
    kept = np.asarray(kept, dtype=bool)
    if result.shape[0] and kept.any():
        result[:, kept] = calibrate(result[:, kept], terms.site_llr, terms.site_frequency, fit)
    return result
