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
for _arr in (_TERM_CENTRES, _TERM_EA, _TERM_EXPM1):
    _arr.setflags(write=False)
del _arr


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


@kernel(
    overloads=(
        (
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.float64,
            numba.int64,
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _cal_viterbi_12_fb(emissions, first, second, penalties, entry, k, alpha, beta, best_wk, best_ku, g, g_wk, g_ku):
    """Exact O(B * K^2) 1+2-homologue forward-backward max-marginal Viterbi for switch-aware calibration."""
    n_states, n_bins = emissions.shape
    n_pairs = len(first)
    for p in range(n_pairs):
        alpha[p, 0] = emissions[p, 0]
    for r in range(k):
        alpha[n_pairs + r, 0] = emissions[n_pairs + r, 0] - entry
    alpha[n_pairs + k, 0] = emissions[n_pairs + k, 0] - 2.0 * entry

    for b in range(1, n_bins):
        c1 = penalties[b - 1]
        c2 = 2.0 * c1
        for r in range(k):
            best_wk[r] = -np.inf
        best0 = -np.inf
        for p in range(n_pairs):
            v = alpha[p, b - 1]
            if v > best0:
                best0 = v
            i = first[p]
            j = second[p]
            if v > best_wk[i]:
                best_wk[i] = v
            if v > best_wk[j]:
                best_wk[j] = v
        best1 = -np.inf
        for r in range(k):
            v = alpha[n_pairs + r, b - 1]
            best_ku[r] = v
            if v > best1:
                best1 = v
        best2 = alpha[n_pairs + k, b - 1]
        all_best = best0
        if best1 > all_best:
            all_best = best1
        if best2 > all_best:
            all_best = best2

        for p in range(n_pairs):
            i = first[p]
            j = second[p]
            s1 = best_wk[i]
            if best_wk[j] > s1:
                s1 = best_wk[j]
            if best_ku[i] > s1:
                s1 = best_ku[i]
            if best_ku[j] > s1:
                s1 = best_ku[j]
            m = alpha[p, b - 1]
            v1 = s1 - c1
            if v1 > m:
                m = v1
            v2 = all_best - c2
            if v2 > m:
                m = v2
            alpha[p, b] = emissions[p, b] + m

        b12 = best1 if best1 > best2 else best2
        c1_ku = c1 + entry
        if c1_ku < 0.0:
            c1_ku = 0.0
        c2_ku = c2 + entry
        if c2_ku < 0.0:
            c2_ku = 0.0
        c2_2u = c2 + 2.0 * entry
        if c2_2u < 0.0:
            c2_2u = 0.0
        for r in range(k):
            m = alpha[n_pairs + r, b - 1]
            v1 = best_wk[r] - c1_ku
            if v1 > m:
                m = v1
            v2 = b12 - c1
            if v2 > m:
                m = v2
            v3 = best0 - c2_ku
            if v3 > m:
                m = v3
            alpha[n_pairs + r, b] = emissions[n_pairs + r, b] + m

        m = alpha[n_pairs + k, b - 1]
        v1 = best1 - c1_ku
        if v1 > m:
            m = v1
        v2 = best0 - c2_2u
        if v2 > m:
            m = v2
        alpha[n_pairs + k, b] = emissions[n_pairs + k, b] + m

    v_star = -np.inf
    last = n_bins - 1
    for st in range(n_states):
        beta[st, last] = 0.0
        if alpha[st, last] > v_star:
            v_star = alpha[st, last]

    for b in range(n_bins - 2, -1, -1):
        c1 = penalties[b]
        c2 = 2.0 * c1
        for st in range(n_states):
            g[st] = beta[st, b + 1] + emissions[st, b + 1]
        for r in range(k):
            g_wk[r] = -np.inf
        g0 = -np.inf
        for p in range(n_pairs):
            v = g[p]
            if v > g0:
                g0 = v
            i = first[p]
            j = second[p]
            if v > g_wk[i]:
                g_wk[i] = v
            if v > g_wk[j]:
                g_wk[j] = v
        g1 = -np.inf
        for r in range(k):
            v = g[n_pairs + r]
            g_ku[r] = v
            if v > g1:
                g1 = v
        g2 = g[n_pairs + k]

        c1_ku = c1 + entry
        if c1_ku < 0.0:
            c1_ku = 0.0
        c2_ku = c2 + entry
        if c2_ku < 0.0:
            c2_ku = 0.0
        c2_2u = c2 + 2.0 * entry
        if c2_2u < 0.0:
            c2_2u = 0.0

        d2_pair = g0 - c2
        v_tmp = g1 - c2_ku
        if v_tmp > d2_pair:
            d2_pair = v_tmp
        v_tmp = g2 - c2_2u
        if v_tmp > d2_pair:
            d2_pair = v_tmp
        for p in range(n_pairs):
            i = first[p]
            j = second[p]
            m = g[p]
            w_ij = g_wk[i] if g_wk[i] > g_wk[j] else g_wk[j]
            v1 = w_ij - c1
            if v1 > m:
                m = v1
            ku_ij = g_ku[i] if g_ku[i] > g_ku[j] else g_ku[j]
            v2 = ku_ij - c1_ku
            if v2 > m:
                m = v2
            if d2_pair > m:
                m = d2_pair
            beta[p, b] = m

        tail_ku = g1 - c1
        v_tmp = g2 - c1_ku
        if v_tmp > tail_ku:
            tail_ku = v_tmp
        v_tmp = g0 - c2
        if v_tmp > tail_ku:
            tail_ku = v_tmp
        for r in range(k):
            m = g[n_pairs + r]
            v1 = g_wk[r] - c1
            if v1 > m:
                m = v1
            if tail_ku > m:
                m = tail_ku
            beta[n_pairs + r, b] = m

        m = g[n_pairs + k]
        v1 = g1 - c1
        if v1 > m:
            m = v1
        v2 = g0 - c2
        if v2 > m:
            m = v2
        beta[n_pairs + k, b] = m

    return v_star


@kernel(
    overloads=((numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.float64, numba.float64),),
    cache=True,
    inline="always",
    nogil=True,
)
def _cal_transition_cost(ua, ub, va, vb, k, c1, entry):
    """Exact 1+2-homologue transition penalty matching _cal_viterbi_12_fb across all state-class pairs."""
    if ua == va and ub == vb:
        return 0.0
    d = 1.0 if (ua == va or ua == vb or ub == va or ub == vb) else 2.0
    unk_u = (1 if ua == k else 0) + (1 if ub == k else 0)
    unk_v = (1 if va == k else 0) + (1 if vb == k else 0)
    add_unk = unk_v - unk_u
    if add_unk > 0:
        cost = d * c1 + float(add_unk) * entry
        return cost if cost > 0.0 else 0.0
    return d * c1


@kernel(
    overloads=((numba.int64, numba.int64, numba.int64, numba.int64, numba.int64),),
    cache=True,
    inline="always",
    nogil=True,
)
def _cal_meet_pairs(m0, m1, c, d, k):
    """Multiset intersection of sorted founder pairs (m0, m1) and (c, d) (k = unknown copy)."""
    y0 = c
    y1 = d
    out0 = k
    out1 = k
    shared = 0
    if m0 < k:
        if y0 == m0:
            y0 = -1
            out0 = m0
            shared = 1
        elif y1 == m0:
            y1 = -1
            out0 = m0
            shared = 1
    if m1 < k:
        matched = False
        if y0 == m1:
            y0 = -1
            matched = True
        elif y1 == m1:
            y1 = -1
            matched = True
        if matched:
            if shared == 0:
                out0 = m1
            else:
                out1 = m1
    if out1 < out0:
        out0, out1 = out1, out0
    return out0, out1


@kernel(
    overloads=(
        (
            numba.int64,
            numba.int64,
            numba.int64,
            numba.int64,
            numba.int64,
            numba.types.Array(numba.int64, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
        ),
    ),
    cache=True,
    inline="always",
    nogil=True,
)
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
        return cohort_ll[s, l]
    if aa < k:
        ha = rows[aa, l]
        if ha >= 0:
            return one_ref[s, l] if ha == 0 else one_alt[s, l]
        return cohort_ll[s, l]
    return cohort_ll[s, l]


@kernel(
    overloads=(
        (
            numba.types.Array(numba.float64, 3, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.float64, 1, "C", readonly=False),
            numba.float64,
            numba.float64,
            numba.boolean,
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _cal_assign_binned_core(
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
    compute_path,
):
    """Sample-parallel per-bin switch-aware forward-backward max-marginal, symmetric tie-band carrier meet,
    per-site panel log-likelihood, and optional coherent Viterbi path ``(a_bin, b_bin)``.
    Strictly row-permutation invariant, 0/1-swap invariant, and thread-count invariant."""
    n, length, _ = logl.shape
    k = rows.shape[0]
    n_bins = len(bin_starts)
    n_pairs = len(first_idx)
    n_states = n_pairs + k + 1

    a_bin = np.empty((n, n_bins), dtype=np.int64) if compute_path else np.empty((0, 0), dtype=np.int64)
    b_bin = np.empty((n, n_bins), dtype=np.int64) if compute_path else np.empty((0, 0), dtype=np.int64)
    car_a = np.empty((n, n_bins), dtype=np.int64)
    car_b = np.empty((n, n_bins), dtype=np.int64)
    panel_ll = np.empty((n, length), dtype=np.float64)
    dom_first = np.empty(n, dtype=np.int64)
    dom_second = np.empty(n, dtype=np.int64)

    k_alloc = max(1, k)

    for s in numba.prange(n):
        em = np.empty((n_states, n_bins), dtype=np.float64)
        alpha = np.empty((n_states, n_bins), dtype=np.float64)
        beta = np.empty((n_states, n_bins), dtype=np.float64)
        best_wk = np.empty(k_alloc, dtype=np.float64)
        best_ku = np.empty(k_alloc, dtype=np.float64)
        g_buf = np.empty(n_states, dtype=np.float64)
        g_wk = np.empty(k_alloc, dtype=np.float64)
        g_ku = np.empty(k_alloc, dtype=np.float64)
        state_sites = np.empty(n_states, dtype=np.int64)
        cand = np.empty(n_states, dtype=np.float64) if compute_path else np.empty(0, dtype=np.float64)
        tied_buf = np.empty(n_states, dtype=np.int64)
        site_vals = np.empty(n_states, dtype=np.float64)

        for bi in range(n_bins):
            lo = bin_starts[bi]
            hi = bin_stops[bi]
            for p in range(n_pairs):
                ia = first_idx[p]
                ib = second_idx[p]
                val = 0.0
                for l in range(lo, hi):
                    ha = rows[ia, l]
                    hb = rows[ib, l]
                    if ha >= 0 and hb >= 0:
                        val += logl[s, l, ha + hb]
                    elif ha >= 0:
                        val += one_ref[s, l] if ha == 0 else one_alt[s, l]
                    elif hb >= 0:
                        val += one_ref[s, l] if hb == 0 else one_alt[s, l]
                    else:
                        val += cohort_ll[s, l]
                em[p, bi] = val
            for r in range(k):
                val = 0.0
                for l in range(lo, hi):
                    hr = rows[r, l]
                    if hr >= 0:
                        val += one_ref[s, l] if hr == 0 else one_alt[s, l]
                    else:
                        val += cohort_ll[s, l]
                em[n_pairs + r, bi] = val
            val = 0.0
            for l in range(lo, hi):
                val += cohort_ll[s, l]
            em[n_pairs + k, bi] = val

        v_star = _cal_viterbi_12_fb(
            em, first_idx, second_idx, penalties, entry, k, alpha, beta, best_wk, best_ku, g_buf, g_wk, g_ku
        )
        thr = v_star - sample_tie
        for st in range(n_states):
            state_sites[st] = 0

        prev_st = 0
        ua = 0
        ub = 0
        prefix_score = 0.0

        for bi in range(n_bins):
            # 1. Optional coherent forward Viterbi decoding (exact prefix_score >= v_star - sample_tie).
            if compute_path:
                if bi == 0:
                    for st in range(n_states):
                        cand[st] = alpha[st, 0] + beta[st, 0]
                    best_st = -1
                    if sample_tie > 0.0:
                        for st in range(n_states):
                            if cand[st] >= thr:
                                best_st = st
                                break
                    if best_st < 0:
                        best_st = 0
                        best_v = cand[0]
                        for st in range(1, n_states):
                            if cand[st] > best_v:
                                best_v = cand[st]
                                best_st = st
                    prefix_score = alpha[best_st, 0]
                    prev_st = best_st
                    if best_st < n_pairs:
                        ua = first_idx[best_st]
                        ub = second_idx[best_st]
                    elif best_st < n_pairs + k:
                        ua = best_st - n_pairs
                        ub = k
                    else:
                        ua = k
                        ub = k
                else:
                    c1 = penalties[bi - 1]
                    for st in range(n_states):
                        if st < n_pairs:
                            va = first_idx[st]
                            vb = second_idx[st]
                        elif st < n_pairs + k:
                            va = st - n_pairs
                            vb = k
                        else:
                            va = k
                            vb = k
                        tc = _cal_transition_cost(ua, ub, va, vb, k, c1, entry)
                        cand[st] = prefix_score - tc + em[st, bi] + beta[st, bi]
                    best_st = -1
                    if sample_tie > 0.0:
                        if cand[prev_st] >= thr:
                            best_st = prev_st
                        else:
                            for st in range(n_states):
                                if cand[st] >= thr:
                                    best_st = st
                                    break
                    if best_st < 0:
                        best_st = prev_st
                        best_v = cand[prev_st]
                        for st in range(n_states):
                            if cand[st] > best_v:
                                best_v = cand[st]
                                best_st = st
                    if best_st < n_pairs:
                        va = first_idx[best_st]
                        vb = second_idx[best_st]
                    elif best_st < n_pairs + k:
                        va = best_st - n_pairs
                        vb = k
                    else:
                        va = k
                        vb = k
                    tc = _cal_transition_cost(ua, ub, va, vb, k, c1, entry)
                    prefix_score = prefix_score - tc + em[best_st, bi]
                    prev_st = best_st
                    ua = va
                    ub = vb
                a_bin[s, bi] = ua
                b_bin[s, bi] = ub

            # 2. Symmetric fewest-unknown-copies tie-band meet & uniform-mixture panel_ll.
            bin_max = alpha[0, bi] + beta[0, bi]
            for st in range(1, n_states):
                v = alpha[st, bi] + beta[st, bi]
                if v > bin_max:
                    bin_max = v
            bin_thr = thr if bin_max >= thr else bin_max

            n_tied = 0
            m0 = k
            m1 = k
            for cat in range(3):
                c_lo = 0 if cat == 0 else (n_pairs if cat == 1 else n_pairs + k)
                c_hi = n_pairs if cat == 0 else (n_pairs + k if cat == 1 else n_states)
                for st in range(c_lo, c_hi):
                    if alpha[st, bi] + beta[st, bi] >= bin_thr:
                        tied_buf[n_tied] = st
                        if st < n_pairs:
                            ca = first_idx[st]
                            cb = second_idx[st]
                        elif st < n_pairs + k:
                            ca = st - n_pairs
                            cb = k
                        else:
                            ca = k
                            cb = k
                        if n_tied == 0:
                            m0 = ca
                            m1 = cb
                        else:
                            m0, m1 = _cal_meet_pairs(m0, m1, ca, cb, k)
                        n_tied += 1
                if n_tied > 0:
                    break
            car_a[s, bi] = m0
            car_b[s, bi] = m1

            lo = bin_starts[bi]
            hi = bin_stops[bi]
            if m0 < k and m1 < k:
                car_st = m0 * k - (m0 * (m0 - 1)) // 2 + (m1 - m0)
            elif m0 < k:
                car_st = n_pairs + m0
            else:
                car_st = n_pairs + k
            state_sites[car_st] += hi - lo

            if n_tied == 1:
                for l in range(lo, hi):
                    panel_ll[s, l] = _cal_site_em(m0, m1, s, l, k, rows, logl, one_ref, one_alt, cohort_ll)
            else:
                log_inv_t = -math.log(float(n_tied))
                for l in range(lo, hi):
                    max_v = -np.inf
                    for ti in range(n_tied):
                        st = tied_buf[ti]
                        if st < n_pairs:
                            ta = first_idx[st]
                            tb = second_idx[st]
                        elif st < n_pairs + k:
                            ta = st - n_pairs
                            tb = k
                        else:
                            ta = k
                            tb = k
                        v = _cal_site_em(ta, tb, s, l, k, rows, logl, one_ref, one_alt, cohort_ll)
                        site_vals[ti] = v
                        if v > max_v:
                            max_v = v
                    if max_v == -np.inf:
                        panel_ll[s, l] = -np.inf
                    else:
                        acc = 0.0
                        for ti in range(n_tied):
                            acc += math.exp(site_vals[ti] - max_v)
                        panel_ll[s, l] = max_v + math.log(acc) + log_inv_t

        dom_cnt = state_sites[0]
        for st in range(1, n_states):
            if state_sites[st] > dom_cnt:
                dom_cnt = state_sites[st]
        d0 = k
        d1 = k
        d_tied = 0
        for st in range(n_states):
            if state_sites[st] == dom_cnt:
                if st < n_pairs:
                    ca = first_idx[st]
                    cb = second_idx[st]
                elif st < n_pairs + k:
                    ca = st - n_pairs
                    cb = k
                else:
                    ca = k
                    cb = k
                if d_tied == 0:
                    d0 = ca
                    d1 = cb
                else:
                    d0, d1 = _cal_meet_pairs(d0, d1, ca, cb, k)
                d_tied += 1
        dom_first[s] = d0
        dom_second[s] = d1

    return dom_first, dom_second, panel_ll, a_bin, b_bin, car_a, car_b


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
    compute_path: bool = True,
):
    """Per-bin switch-aware assignment wrapper; computes Viterbi ``(a_bin, b_bin)`` only when requested."""
    with bounded_team(max(1, int(logl.shape[0]))):
        return _cal_assign_binned_core(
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
            bool(compute_path),
        )


@kernel(
    overloads=(
        (
            numba.types.Array(numba.float64, 3, "C", readonly=False),
            numba.types.Array(numba.boolean, 2, "C", readonly=True),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.float64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.float64,
            numba.types.Array(numba.float64, 1, "C", readonly=True),
            numba.types.Array(numba.float64, 1, "C", readonly=True),
            numba.int64,
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _cal_heldout_binned_kernel(
    logl, observed, one_ref, one_alt, rows, bin_starts, bin_stops, a_bin, b_bin, cell_tie, ev_edges, tm_edges, lanes
):
    """Parallel, exact swap-symmetric held-out carrier histogram from per-bin assignments with O(log E) bin lookup."""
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
        for bi in range(b_lo, b_hi):
            lo = bin_starts[bi]
            hi = bin_stops[bi]
            for l in range(lo, hi):
                for r in range(k):
                    cnt = 0
                    tot_e = 0.0
                    for s in range(n):
                        if not observed[s, l]:
                            continue
                        aa = a_bin[s, bi]
                        bb = b_bin[s, bi]
                        if aa == r and bb == r:
                            d = logl[s, l, 2] - logl[s, l, 0]
                        elif aa == r and bb < k:
                            hb = rows[bb, l]
                            d = (one_alt[s, l] - one_ref[s, l]) if hb < 0 else (logl[s, l, hb + 1] - logl[s, l, hb])
                        elif bb == r and aa < k:
                            ha = rows[aa, l]
                            d = (one_alt[s, l] - one_ref[s, l]) if ha < 0 else (logl[s, l, ha + 1] - logl[s, l, ha])
                        elif aa == r and bb == k:
                            d = one_alt[s, l] - one_ref[s, l]
                        else:
                            continue
                        if abs(d) > cell_tie:
                            ds[cnt] = d
                            tot_e += d
                            cnt += 1
                    if cnt < 2:
                        continue
                    for ci in range(cnt):
                        d_n = ds[ci]
                        e_rest = tot_e - d_n
                        mag = abs(e_rest)
                        if mag <= cell_tie:
                            continue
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
                        lane_hist[lane, lo_e, lo_d] += 1.0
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
    q0, q2 = cohort[..., 0], cohort[..., 1]
    q1 = np.clip(1.0 - (q0 + q2), 0.0, 1.0)
    e0, e1, e2 = np.exp(logl[..., 0]), np.exp(logl[..., 1]), np.exp(logl[..., 2])
    cohort_ll = np.ascontiguousarray(np.log(np.clip((q0 * e0 + q2 * e2) + q1 * e1, _FLOOR, None)), dtype=np.float64)
    f, not_f = _allele_frequencies(cohort)
    log_f = np.log(np.clip(f, _FLOOR, 1.0))
    log_not_f = np.log(np.clip(not_f, _FLOOR, 1.0))
    one_ref = np.ascontiguousarray(np.logaddexp(log_not_f + logl[..., 0], log_f + logl[..., 1]), dtype=np.float64)
    one_alt = np.ascontiguousarray(np.logaddexp(log_not_f + logl[..., 1], log_f + logl[..., 2]), dtype=np.float64)
    first_index, second_index = np.triu_indices(k)
    first_index = np.ascontiguousarray(first_index, dtype=np.int64)
    second_index = np.ascontiguousarray(second_index, dtype=np.int64)

    resolved_morgans = _resolve_morgans(length, positions, genetic_map, morgans)
    if resolved_morgans is not None and length > 1:
        bin_starts, bin_stops = _cal_hmm_bins(resolved_morgans, max_bin_morgans)
        if len(bin_starts) > 1:
            penalties = _cal_edge_penalties(resolved_morgans, bin_starts, bin_stops, k)
            first, second, panel, _, _, _, _ = _cal_assign_binned_kernel(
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
                compute_path=False,
            )
            return first, second, panel, cohort_ll

    scores = [np.empty((n, 0))]
    has_undet = bool((h < 0).any()) if k else False
    if k:
        if not has_undet:
            dosage = h[first_index] + h[second_index]  # S x L
            p0 = logl[:, :, 0] @ (dosage == 0).T.astype(np.float64)
            p1 = logl[:, :, 1] @ (dosage == 1).T.astype(np.float64)
            p2 = logl[:, :, 2] @ (dosage == 2).T.astype(np.float64)
            pair = (p0 + p2) + p1
            single = one_ref @ (h == 0).T.astype(np.float64) + one_alt @ (h == 1).T.astype(np.float64)
        else:
            ha, hb = h[first_index], h[second_index]
            both_known = (ha >= 0) & (hb >= 0)
            one_known = (ha >= 0) ^ (hb >= 0)
            both_undet = (ha < 0) & (hb < 0)
            dosage = np.where(both_known, ha + hb, -1)
            known_allele = np.where(ha >= 0, ha, hb)
            p0 = logl[:, :, 0] @ (dosage == 0).T.astype(np.float64)
            p1 = logl[:, :, 1] @ (dosage == 1).T.astype(np.float64)
            p2 = logl[:, :, 2] @ (dosage == 2).T.astype(np.float64)
            pr = one_ref @ (one_known & (known_allele == 0)).T.astype(np.float64)
            pa = one_alt @ (one_known & (known_allele == 1)).T.astype(np.float64)
            pu = cohort_ll @ both_undet.T.astype(np.float64)
            pair = ((p0 + p2) + p1) + (pr + pa) + pu
            single = (
                (one_ref @ (h == 0).T.astype(np.float64) + one_alt @ (h == 1).T.astype(np.float64))
                + cohort_ll @ (h < 0).T.astype(np.float64)
            )
        scores = [pair, single - entry]
    scores.append((cohort_ll.sum(axis=1) - 2.0 * entry)[:, None])
    all_scores = np.concatenate(scores, axis=1)
    tie = max(0.0, float(sample_tie))
    pairs = len(first_index)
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
            out_p = cohort_ll[is_pair].copy()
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
        sites_idx = np.arange(length)[None, :]
        for s in tied_samples:
            t_states = np.flatnonzero(mask_cat[s])
            if t_states[0] < pairs:
                ia = first_index[t_states]
                ib = second_index[t_states]
                m0 = int(ia[0])
                m1 = int(ib[0])
                for idx in range(1, len(t_states)):
                    m0, m1 = _cal_meet_pairs(m0, m1, int(ia[idx]), int(ib[idx]), k)
                ha_t, hb_t = h[ia], h[ib]
                if not has_undet:
                    em_t = logl[s][sites_idx, ha_t + hb_t]
                else:
                    both_k = (ha_t >= 0) & (hb_t >= 0)
                    one_k = (ha_t >= 0) ^ (hb_t >= 0)
                    em_t = np.broadcast_to(cohort_ll[s], (len(t_states), length)).copy()
                    if both_k.any():
                        vals = logl[s][sites_idx, np.where(both_k, ha_t + hb_t, 0)]
                        em_t = np.where(both_k, vals, em_t)
                    if one_k.any():
                        ka = np.where(ha_t >= 0, ha_t, hb_t)
                        em_t = np.where(one_k, np.where(ka == 0, one_ref[s][None, :], one_alt[s][None, :]), em_t)
            else:
                r_idx = t_states - pairs
                m0 = int(r_idx[0])
                m1 = k
                for idx in range(1, len(t_states)):
                    m0, m1 = _cal_meet_pairs(m0, m1, int(r_idx[idx]), k, k)
                hr_t = h[r_idx]
                em_t = np.where(
                    hr_t == 0, one_ref[s][None, :], np.where(hr_t == 1, one_alt[s][None, :], cohort_ll[s][None, :])
                )
            first[s] = m0
            second[s] = m1
            if length:
                m_t = em_t.max(axis=0)
                panel[s] = m_t + np.log(np.exp(em_t - m_t[None, :]).mean(axis=0))
    return first, second, panel, cohort_ll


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
            q0, q2 = cohort[..., 0], cohort[..., 1]
            q1 = np.clip(1.0 - (q0 + q2), 0.0, 1.0)
            e0, e1, e2 = np.exp(logl[..., 0]), np.exp(logl[..., 1]), np.exp(logl[..., 2])
            cohort_ll = np.ascontiguousarray(
                np.log(np.clip((q0 * e0 + q2 * e2) + q1 * e1, _FLOOR, None)), dtype=np.float64
            )
            log_f = np.log(np.clip(f_all, _FLOOR, 1.0))
            log_not_f = np.log(np.clip(not_f_all, _FLOOR, 1.0))
            one_ref = np.ascontiguousarray(
                np.logaddexp(log_not_f + logl[..., 0], log_f + logl[..., 1]), dtype=np.float64
            )
            one_alt = np.ascontiguousarray(
                np.logaddexp(log_not_f + logl[..., 1], log_f + logl[..., 2]), dtype=np.float64
            )
            first_idx, second_idx = np.triu_indices(k)
            first_idx = np.ascontiguousarray(first_idx, dtype=np.int64)
            second_idx = np.ascontiguousarray(second_idx, dtype=np.int64)
            penalties = _cal_edge_penalties(resolved_morgans, bin_starts, bin_stops, k)
            _, _, panel, _, _, car_a, car_b = _cal_assign_binned_kernel(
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
                compute_path=False,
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
        d = np.where(np.abs(d) > float(cell_tie), d, 0.0)
        starts = np.flatnonzero(np.r_[True, founder[1:] != founder[:-1]])
        evidence = np.add.reduceat(d, starts, axis=0)  # rows with carriers x L
        group = np.cumsum(np.r_[False, founder[1:] != founder[:-1]])
        rest = evidence[group] - d
        keep = (d != 0.0) & (np.abs(rest) > float(cell_tie))
        aligned = (d * np.sign(rest))[keep]
        cells = _bin(CALIBRATION_EVIDENCE_EDGES, np.abs(rest[keep])) * n_d + _bin(CALIBRATION_TERM_EDGES, aligned)
        heldout = np.bincount(cells, minlength=n_e * n_d).astype(np.float64).reshape(n_e, n_d)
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
    """Maximum-likelihood share s of failed sites by EM over the two-class mixture of site log-likelihood ratios."""
    llr = np.asarray(site_llr, dtype=np.float64)
    llr = llr[~np.isnan(llr)]
    if llr.size == 0:
        return 0.0
    posinf = np.isposinf(llr)
    finite_or_neginf = llr[~posinf]
    n_posinf = int(posinf.sum())
    total_n = int(llr.size)
    s = _FAILURE_START
    for _ in range(_FAILURE_ITERATIONS):
        log_not_s = math.log1p(-s)
        if finite_or_neginf.size:
            a = math.log(s) + finite_or_neginf
            mean_posterior = (float(np.exp(a - np.logaddexp(a, log_not_s)).sum()) + n_posinf) / total_n
        else:
            mean_posterior = 1.0
        updated = float(np.clip(mean_posterior, *_FAILURE_BOUNDS))
        if abs(updated - s) < _FAILURE_TOLERANCE:
            s = updated
            break
        s = updated
    return s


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
    values = np.full(len(weights), np.nan)
    values[fitted] = np.array([u for _counts, u, count in blocks for _ in range(count)], dtype=np.float64)
    last = values[fitted][0]
    for index in range(len(values)):
        if np.isnan(values[index]):
            values[index] = last
        last = values[index]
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
        right = 1.0 / (1.0 + np.exp(-fit.map_logit[_bin(CALIBRATION_EVIDENCE_EDGES, magnitude)]))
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
