"""Exact conditional block and site posteriors for final-state release (FP15/FP16)."""

import math
from typing import Any, NamedTuple

import numpy as np

from ...core.kernels import kernel, overload_table, ro_view
from ...core.numerics import log_add
from ..shared.observation import misread_unordered
from .kernels import _read_E, gauge_children_terms, slot_init, slot_label, subtree_terms
from .parameters import IMPOSSIBLE_LOG_WEIGHT, POSTERIOR_LOG_FLOOR
from .transitions import (
    LinSlot,
    guarded_add,
    lin_slot_from_packed,
    log_slot_from_packed,
    mix_gauge_log_pair,
    namedtuple_type,
    step_lin_bwd_2d,
    step_lin_fwd_2d,
    step_log_bwd_2d,
    step_log_fwd_2d,
)

NEG = IMPOSSIBLE_LOG_WEIGHT
_NEG_GUARD = NEG * 0.5
_LINEAR_LOG_FLOOR = -250.0  # exp(-250) * exp(-250) = exp(-500) ≈ 7.1e-218 >> float64 subnormal 2.2e-308
_EMPTY_F64_1 = ro_view(np.empty(0, dtype=np.float64))
_EMPTY_F32_2 = np.empty((0, 0), dtype=np.float32)
# Half-width of the symmetric cumulative-weight smoothing window around W/2 in _weighted_median_inplace (D10-19).
# Equals half a unit-weight witness site (full window = 1.0) so all equal-weight bins match np.median exactly
# (both odd and even n) while joining the total_w < 1.0 shrinkage smoothly at W = 1.0.
_QUANTILE_HALF_BAND = 0.5


class _StepWorkspace(NamedTuple):
    """Reusable per-call scratch buffers for factorized forward/backward transitions."""

    step: Any
    Bm: Any
    buf0: Any
    buf1: Any
    buf2: Any
    col_a: Any
    col_b: Any
    pref: Any
    ubuf: Any
    p_diag0: Any
    p_move0: Any
    p_enter0: Any
    p_diag1: Any
    p_move1: Any
    p_enter1: Any


_WS_T = namedtuple_type(_StepWorkspace, "f64[3]*2, f64[2]*3, f64[1]*10")

_OVERLOADS = overload_table(
    {
        "_pack_slot_transitions_kernel": "i64*3, f64[2], f64[2], f64[1]*6, f64[1]:ro, b",
        "_fill_bin_emissions": (
            "i64*2, i64[1]*2, i64*3, f32[4]|f64[4], i64[3], i8[3], i64[2], i64[1], i8[1],"
            " f64*2, f64[1], f64[1]*2, f64[2], i64[1]*2, f64[3]"
        ),
        "_block_tables_kernel": (
            "i64, i64[1], i64[1], f32[4]|f64[4], i64[3], i8[3], i64[2], i64[1], i64[1], i8[1],"
            " i64, f64[2], f64[2], f64[1]*5, f64, f64, f64[1], f64[1]:ro, b"
        ),
        "_alloc_step_workspace": "i64*4",
        "_slice_max_g": "f64[3], i64",
        "_slice_max_2g": "f64[3]",
        "_fill_slice_g": "f64[3], i64, f64",
        "_fill_slice_2g": "f64[3], f64",
        "_exp_slice_g": "f64[3], i64, f64, f64[2]",
        "_lin_gauge_safe": "f64*6",
        "_gauge_lin_weights": "f64*7",
        "_mix_gauge_lin_pair": "f64*7",
        "_step_fwd_slice": (
            "f64[3], i64, f64, b, f64[2]*2, i64*2,"
            " i64, f64*3, f64[1]*3, i64, f64*3, f64[1]*3,"
            " f64[2]*3, f64[1]*3, f64[3], b"
        ),
        "_step_fwd_into": "f64[3], f64[2]*3, i64*2, f64[3], WS",
        "_step_bwd_into": "f64[3], f64[2]*3, i64*2, f64[3], WS",
        "_normalize_bin_posterior": "f64[3], f64[3], f64[2]",
        "forward_backward": "f64[4], f64[2], f64[2], f64[3], i64, b[2]",
        "chain_messages": "f64[4], f64[2], f64[2], f64[3]",
        "posterior_bins": "f64[4], f64[4]",
        "restricted": "f64[3], b[2]",
        "forward_from": "f64[3], f64[4], f64[2], f64[2], f64[3], i64, i64",
        "backward_to": "f64[3], f64[4], f64[2], f64[2], f64[3], i64, i64, b[2]",
        "_flip_pair": "f64*12, f64[2], i64, f64*3, b",
        "site_posteriors": (
            "f64[3], i64[1], i8[2]|i8[2]:F, f32[2], f64[2], f64, f64[2], i64[2], f64[2], f64",
            # The tiny-flip cancellation check uses double precision likelihoods with C-order alleles.
            "f64[3], i64[1], i8[2], f64[2], f64[2], f64, f64[2], i64[2], f64[2], f64",
        ),
        "_site_calls_kernel": "f64[2], f64[2], f64, f64, i8[2], b[1], f32[2]|f32[2]:A, b",
        "label_pairs": "f64[3], i64[2], i64[2], i64",
        "_median_inplace": "f64[1], i64",
        "_dnf_partition_weighted": "f64[1], f64[1], i64, i64",
        "_weighted_median_inplace": "f64[1], f64[1], i64",
        "orientation": "f64[2], i64[1], f64, i64",
    },
    WS=_WS_T,
)


@kernel(overloads=_OVERLOADS["_pack_slot_transitions_kernel"], cache=True, nogil=True)
def _pack_slot_transitions_kernel(kind, B, S, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, has_bstay):
    """Compact O(B * S) factorized representation of slot_log_transition (replaces dense [B, n, n]).

    Row 0 stores header metadata and the bin-invariant destination law:
      T[0, 0] = kind (0.0 or 1.0), T[0, 1] = S,
      T[0, 8 : 8 + S] = ldest, T[0, 8 + S : 8 + 2 * S] = exp(ldest).
    Row b (1 <= b < B) stores edge b - 1:
      T[b, 0] = 1.0 if all transition entries on edge b are finite, >= _LINEAR_LOG_FLOOR, and lstay >= lmove;
      T[b, 1..5] = (c_stay, c_swap, ain, l_exit, l_bstay) for linked slots (0.0 for free slots);
      T[b, 8 : 8 + S] = lstay[b - 1], T[b, 8 + S : 8 + 2 * S] = lmove[b - 1].
    """
    T = np.zeros((B, 8 + 2 * S), dtype=np.float64)
    if B == 0:
        return T
    T[0, 0] = float(kind)
    T[0, 1] = float(S)
    for l in range(S):
        ld = ldest[l]
        T[0, 8 + l] = ld
        T[0, 8 + S + l] = math.exp(ld) if ld > -745.0 else 0.0
    log_half = math.log(0.5)
    for b in range(1, B):
        eb = b - 1
        use_lin = True
        if kind == 1:
            c_stay = astay[eb] + mstay[eb]
            c_swap = astay[eb] + mmove[eb]
            l_ain = ain[eb]
            l_exit = bout[eb] + log_half
            if has_bstay:
                l_bstay = bstay[eb]
            else:
                exp_bout = math.exp(bout[eb])
                l_bstay = math.log1p(-exp_bout) if exp_bout < 1.0 else NEG
            T[b, 1] = c_stay
            T[b, 2] = c_swap
            T[b, 3] = l_ain
            T[b, 4] = l_exit
            T[b, 5] = l_bstay
            if not (
                math.isfinite(c_stay)
                and math.isfinite(c_swap)
                and math.isfinite(l_ain)
                and math.isfinite(l_exit)
                and math.isfinite(l_bstay)
                and c_stay >= _LINEAR_LOG_FLOOR
                and c_swap >= _LINEAR_LOG_FLOOR
                and l_exit >= _LINEAR_LOG_FLOOR
            ):
                use_lin = False
            for l in range(S):
                ls = lstay[eb, l]
                lm = lmove[eb, l]
                ld = ldest[l]
                T[b, 8 + l] = ls
                T[b, 8 + S + l] = lm
                if use_lin:
                    if not (
                        math.isfinite(ls)
                        and math.isfinite(lm)
                        and math.isfinite(ld)
                        and ls >= lm
                        and (l_ain + ld) >= _LINEAR_LOG_FLOOR
                        and (l_bstay + ls) >= _LINEAR_LOG_FLOOR
                        and (l_bstay + lm) >= _LINEAR_LOG_FLOOR
                    ):
                        use_lin = False
        else:
            for l in range(S):
                ls = lstay[eb, l]
                lm = lmove[eb, l]
                T[b, 8 + l] = ls
                T[b, 8 + S + l] = lm
                if use_lin:
                    if not (
                        math.isfinite(ls)
                        and math.isfinite(lm)
                        and ls >= lm
                        and ls >= _LINEAR_LOG_FLOOR
                        and lm >= _LINEAR_LOG_FLOOR
                    ):
                        use_lin = False
        T[b, 0] = 1.0 if use_lin else 0.0
    return T


def _pack_slot_transitions(kind, B, S, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay=None):
    """Compact O(B * S) factorized representation of slot_log_transition (replaces dense [B, n, n])."""
    has_bstay = np.bool_(bstay is not None)
    bstay_arr = _EMPTY_F64_1 if bstay is None else ro_view(bstay)
    return _pack_slot_transitions_kernel(
        kind, B, S, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay_arr, has_bstay
    )


@kernel(overloads=_OVERLOADS["_fill_bin_emissions"], cache=True, inline="always", nogil=True)
def _fill_bin_emissions(
    n, b, kinds, parents, n0, n1, G, E, X, V, par, desc, mark,
    init_copy, init_bottom, ldest, F0, F1, Pm, lab0, lab1, em_b,
):
    """Populate one bin's slot labels ``lab0, lab1`` and log emissions ``em_b [n0, n1, G]`` (bin 0 includes init)."""
    for s0 in range(n0):
        lab0[s0] = slot_label(kinds[0], parents[0], s0, X, b)
    for s1 in range(n1):
        lab1[s1] = slot_label(kinds[1], parents[1], s1, X, b)
    for g in range(G):
        hp = subtree_terms(n, b, g, E, X, V, par, desc, mark, F0, F1, Pm)
        for s0 in range(n0):
            l0 = lab0[s0]
            for s1 in range(n1):
                l1 = lab1[s1]
                e = _read_E(E, n, l0, l1, b) + F0[l0] + F1[l1]
                if hp:
                    e += Pm[l0, l1]
                if b == 0:
                    e += slot_init(kinds[0], s0, init_copy, init_bottom, ldest) + slot_init(
                        kinds[1], s1, init_copy, init_bottom, ldest
                    )
                em_b[s0, s1, g] = e


@kernel(overloads=_OVERLOADS["_block_tables_kernel"], cache=True, nogil=True)
def _block_tables_kernel(
    n,
    kinds,
    parents,
    E,
    X,
    V,
    par,
    desc,
    child_tracks,
    mark,
    S,
    lstay,
    lmove,
    mstay,
    mmove,
    ain,
    astay,
    bout,
    init_copy,
    init_bottom,
    ldest,
    bstay,
    has_bstay,
):
    """The block's factors for forward_backward: em [B, n0, n1, G] (bin 0 includes the slots' initial terms), compact
    factorized slot transitions T0, T1 [B, 8 + 2*S] and gauge transition TG [B, 2, 2], and slot labels per bin."""
    B = E.shape[3]
    n0 = S + 2 if kinds[0] == 1 else S
    n1 = S + 2 if kinds[1] == 1 else S
    G = 2 if len(child_tracks) > 0 else 1
    em = np.empty((B, n0, n1, G))
    TG = np.zeros((B, 2, 2))
    labs0 = np.empty((B, n0), dtype=np.int64)
    labs1 = np.empty((B, n1), dtype=np.int64)
    F0 = np.zeros(S)
    F1 = np.zeros(S)
    Pm = np.zeros((S, S))
    for b in range(B):
        _fill_bin_emissions(
            n, b, kinds, parents, n0, n1, G, E, X, V, par, desc, mark,
            init_copy, init_bottom, ldest, F0, F1, Pm, labs0[b], labs1[b], em[b],
        )
        if b > 0 and G == 2:
            for h in range(2):
                for g in range(2):
                    TG[b, h, g] = gauge_children_terms(b, h, g, V, child_tracks, mstay, mmove)
    T0 = _pack_slot_transitions_kernel(
        kinds[0], B, S, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, has_bstay
    )
    T1 = _pack_slot_transitions_kernel(
        kinds[1], B, S, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, has_bstay
    )
    return em, T0, T1, TG, labs0, labs1


def block_tables(
    n,
    kinds,
    parents,
    E,
    X,
    V,
    par,
    desc,
    child_tracks,
    mark,
    S,
    lstay,
    lmove,
    mstay,
    mmove,
    ain,
    astay,
    bout,
    init_copy,
    init_bottom,
    ldest,
    bstay=None,
):
    """The block's factors for forward_backward: em [B, n0, n1, G] (bin 0 includes the slots' initial terms), compact
    factorized slot transitions T0, T1 [B, 8 + 2*S] and gauge transition TG [B, 2, 2], and slot labels per bin."""
    has_bstay = np.bool_(bstay is not None)
    bstay_arr = _EMPTY_F64_1 if bstay is None else ro_view(bstay)
    return _block_tables_kernel(
        n, kinds, parents, E, X, V, par, desc, child_tracks, mark, S,
        lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest, bstay_arr, has_bstay,
    )


@kernel(overloads=_OVERLOADS["_alloc_step_workspace"], cache=True, inline="always", nogil=True)
def _alloc_step_workspace(n0, n1, G, S):
    """Allocate reusable per-call scratch buffers for factorized chain transitions."""
    return _StepWorkspace(
        np.empty((n0, n1, G)),
        np.empty((n0, n1, G)),
        np.empty((n0, n1)),
        np.empty((n0, n1)),
        np.empty((n0, n1)),
        np.empty(n1),
        np.empty(n1),
        np.empty(S),
        np.empty(S),
        np.empty(S),
        np.empty(S),
        np.empty(S),
        np.empty(S),
        np.empty(S),
        np.empty(S),
    )


@kernel(overloads=_OVERLOADS["_slice_max_g"], cache=True, inline="always", nogil=True)
def _slice_max_g(arr, h):
    """Return max(arr[:, :, h]) initialized at ``NEG``."""
    n0, n1 = arr.shape[0], arr.shape[1]
    m = NEG
    for r0 in range(n0):
        for r1 in range(n1):
            v = arr[r0, r1, h]
            if v > m:
                m = v
    return m


@kernel(overloads=_OVERLOADS["_slice_max_2g"], cache=True, inline="always", nogil=True)
def _slice_max_2g(arr):
    """Return ``(max(arr[:, :, 0]), max(arr[:, :, 1]))`` in one contiguous pass initialized at ``NEG``."""
    n0, n1 = arr.shape[0], arr.shape[1]
    m_0 = NEG
    m_1 = NEG
    for r0 in range(n0):
        for r1 in range(n1):
            v0 = arr[r0, r1, 0]
            if v0 > m_0:
                m_0 = v0
            v1 = arr[r0, r1, 1]
            if v1 > m_1:
                m_1 = v1
    return m_0, m_1


@kernel(overloads=_OVERLOADS["_fill_slice_g"], cache=True, inline="always", nogil=True)
def _fill_slice_g(arr, h, val):
    """Fill ``arr[:, :, h] = val``."""
    n0, n1 = arr.shape[0], arr.shape[1]
    for r0 in range(n0):
        for r1 in range(n1):
            arr[r0, r1, h] = val


@kernel(overloads=_OVERLOADS["_fill_slice_2g"], cache=True, inline="always", nogil=True)
def _fill_slice_2g(arr, val):
    """Fill ``arr[:, :, 0] = arr[:, :, 1] = val`` in one contiguous pass."""
    n0, n1 = arr.shape[0], arr.shape[1]
    for r0 in range(n0):
        for r1 in range(n1):
            arr[r0, r1, 0] = val
            arr[r0, r1, 1] = val


@kernel(overloads=_OVERLOADS["_exp_slice_g"], cache=True, inline="always", nogil=True)
def _exp_slice_g(src, h, m_h, dst):
    """Fill ``dst[r0, r1] = exp(src[r0, r1, h] - m_h)`` (0.0 below -745.0) in one pass."""
    n0, n1 = src.shape[0], src.shape[1]
    for r0 in range(n0):
        for r1 in range(n1):
            d = src[r0, r1, h] - m_h
            dst[r0, r1] = math.exp(d) if d > -745.0 else 0.0


@kernel(overloads=_OVERLOADS["_lin_gauge_safe"], cache=True, inline="always", nogil=True)
def _lin_gauge_safe(m_0, m_1, t00, t01, t10, t11):
    """Return ``(safe, tg_max)`` for combining two gauges in linear space without underflow."""
    tg_max = max(max(t00, t01), max(t10, t11))
    tg_min = min(min(t00, t01), min(t10, t11))
    both_live = m_0 > _NEG_GUARD and m_1 > _NEG_GUARD
    safe = (
        tg_max > _NEG_GUARD
        and (tg_min - tg_max) >= -200.0
        and (not both_live or abs(m_0 - m_1) <= 200.0)
    )
    return safe, tg_max


@kernel(overloads=_OVERLOADS["_gauge_lin_weights"], cache=True, inline="always", nogil=True)
def _gauge_lin_weights(m_0, m_1, a00, a10, a01, a11, tg_max):
    """Return ``(shift, k00, k10, k01, k11)`` for the 2x2 linear gauge mix."""
    m_base = m_0 if m_0 >= m_1 else m_1
    k00 = math.exp((m_0 - m_base) + (a00 - tg_max)) if m_0 > _NEG_GUARD else 0.0
    k10 = math.exp((m_1 - m_base) + (a10 - tg_max)) if m_1 > _NEG_GUARD else 0.0
    k01 = math.exp((m_0 - m_base) + (a01 - tg_max)) if m_0 > _NEG_GUARD else 0.0
    k11 = math.exp((m_1 - m_base) + (a11 - tg_max)) if m_1 > _NEG_GUARD else 0.0
    return m_base + tg_max, k00, k10, k01, k11


@kernel(overloads=_OVERLOADS["_mix_gauge_lin_pair"], cache=True, inline="always", nogil=True)
def _mix_gauge_lin_pair(b0, b1, k00, k10, k01, k11, shift):
    """Mix two scaled linear gauge slices and return log-space ``(o0, o1)``."""
    c0 = k00 * b0 + k10 * b1
    c1 = k01 * b0 + k11 * b1
    return (shift + math.log(c0) if c0 > 0.0 else NEG), (shift + math.log(c1) if c1 > 0.0 else NEG)


@kernel(overloads=_OVERLOADS["_step_fwd_slice"], cache=True, inline="always", nogil=True)
def _step_fwd_slice(
    prev, h, m_h, use_lin, T0, T1, b, S,
    k0, cs0, cw0, ex0, pd0, pm0, pe0,
    k1, cs1, cw1, ex1, pd1, pm1, pe1,
    buf0, buf1, buf2, col_a, col_b, pref, dst, log_out,
):
    """Advance one gauge slice ``prev[:, :, h]`` forward into ``dst[:, :, h]`` (linear or log)."""
    n0, n1 = prev.shape[0], prev.shape[1]
    if m_h <= _NEG_GUARD:
        _fill_slice_g(dst, h, NEG if log_out else 0.0)
        return
    if use_lin:
        _exp_slice_g(prev, h, m_h, buf0)
        lin0 = LinSlot(k0, cs0, cw0, ex0, pd0, pm0, pe0)
        lin1 = LinSlot(k1, cs1, cw1, ex1, pd1, pm1, pe1)
        step_lin_fwd_2d(buf0, buf1, buf2, col_a, col_b, S, lin0, lin1)
        if log_out:
            for s0 in range(n0):
                for s1 in range(n1):
                    v = buf2[s0, s1]
                    dst[s0, s1, h] = m_h + math.log(v) if v > 0.0 else NEG
        else:
            for s0 in range(n0):
                for s1 in range(n1):
                    dst[s0, s1, h] = buf2[s0, s1]
    else:
        for r0 in range(n0):
            for r1 in range(n1):
                buf0[r0, r1] = prev[r0, r1, h]
        log0 = log_slot_from_packed(T0, b)
        log1 = log_slot_from_packed(T1, b)
        step_log_fwd_2d(buf0, buf1, buf2, pref, S, log0, log1, _NEG_GUARD)
        for s0 in range(n0):
            for s1 in range(n1):
                dst[s0, s1, h] = buf2[s0, s1]


@kernel(overloads=_OVERLOADS["_step_fwd_into"], cache=True, nogil=True)
def _step_fwd_into(prev, T0, T1, TGb, b, G, out, ws):
    """Zero-allocation forward transition: ``out[s0, s1, g] = logsumexp (prev + T0 + T1 + TG)``."""
    # Unpack workspace once so inlined helpers and loops emit zero per-attribute NRT refcount traffic.
    Bm, buf0, buf1, buf2 = ws.Bm, ws.buf0, ws.buf1, ws.buf2
    col_a, col_b, pref = ws.col_a, ws.col_b, ws.pref
    pd0, pm0, pe0 = ws.p_diag0, ws.p_move0, ws.p_enter0
    pd1, pm1, pe1 = ws.p_diag1, ws.p_move1, ws.p_enter1
    n0, n1 = prev.shape[0], prev.shape[1]
    S = np.int64(int(T0[0, 1]))
    use_lin = bool(T0[b, 0] > 0.5 and T1[b, 0] > 0.5)
    k0 = k1 = np.int64(0)
    cs0 = cw0 = ex0 = cs1 = cw1 = ex1 = 0.0
    if use_lin:
        lin0 = lin_slot_from_packed(T0, b, pd0, pm0, pe0)
        lin1 = lin_slot_from_packed(T1, b, pd1, pm1, pe1)
        k0, cs0, cw0, ex0 = lin0.kind, lin0.c_stay, lin0.c_swap, lin0.exit_w
        k1, cs1, cw1, ex1 = lin1.kind, lin1.c_stay, lin1.c_swap, lin1.exit_w
    if G == 1:
        m_0 = _slice_max_g(prev, np.int64(0))
        _step_fwd_slice(
            prev, np.int64(0), m_0, use_lin, T0, T1, b, S,
            k0, cs0, cw0, ex0, pd0, pm0, pe0, k1, cs1, cw1, ex1, pd1, pm1, pe1,
            buf0, buf1, buf2, col_a, col_b, pref, out, np.bool_(True),
        )
        return

    m_0, m_1 = _slice_max_2g(prev)
    t00, t01, t10, t11 = TGb[0, 0], TGb[0, 1], TGb[1, 0], TGb[1, 1]
    if use_lin:
        lin_gauge, tg_max = _lin_gauge_safe(m_0, m_1, t00, t01, t10, t11)
        if lin_gauge:
            if m_0 <= _NEG_GUARD and m_1 <= _NEG_GUARD:
                _fill_slice_2g(out, NEG)
                return
            for h in range(2):
                m_h = m_0 if h == 0 else m_1
                _step_fwd_slice(
                    prev, np.int64(h), m_h, np.bool_(True), T0, T1, b, S,
                    k0, cs0, cw0, ex0, pd0, pm0, pe0, k1, cs1, cw1, ex1, pd1, pm1, pe1,
                    buf0, buf1, buf2, col_a, col_b, pref, Bm, np.bool_(False),
                )
            shift, k00, k10, k01, k11 = _gauge_lin_weights(m_0, m_1, t00, t10, t01, t11, tg_max)
            for s0 in range(n0):
                for s1 in range(n1):
                    o0, o1 = _mix_gauge_lin_pair(Bm[s0, s1, 0], Bm[s0, s1, 1], k00, k10, k01, k11, shift)
                    out[s0, s1, 0] = o0
                    out[s0, s1, 1] = o1
            return
    for h in range(2):
        m_h = m_0 if h == 0 else m_1
        _step_fwd_slice(
            prev, np.int64(h), m_h, use_lin, T0, T1, b, S,
            k0, cs0, cw0, ex0, pd0, pm0, pe0, k1, cs1, cw1, ex1, pd1, pm1, pe1,
            buf0, buf1, buf2, col_a, col_b, pref, Bm, np.bool_(True),
        )
    for s0 in range(n0):
        for s1 in range(n1):
            o0, o1 = mix_gauge_log_pair(Bm[s0, s1, 0], Bm[s0, s1, 1], t00, t10, t01, t11, _NEG_GUARD)
            out[s0, s1, 0] = o0
            out[s0, s1, 1] = o1


@kernel(overloads=_OVERLOADS["_step_bwd_into"], cache=True, nogil=True)
def _step_bwd_into(nxt, T0, T1, TGb, b, G, out, ws):
    """Zero-allocation backward transition: ``out[r0, r1, h] = logsumexp (T0 + T1 + TG + nxt)``."""
    buf0, buf1, buf2 = ws.buf0, ws.buf1, ws.buf2
    col_a, col_b, pref, ubuf = ws.col_a, ws.col_b, ws.pref, ws.ubuf
    pd0, pm0, pe0 = ws.p_diag0, ws.p_move0, ws.p_enter0
    pd1, pm1, pe1 = ws.p_diag1, ws.p_move1, ws.p_enter1
    n0, n1 = nxt.shape[0], nxt.shape[1]
    S = np.int64(int(T0[0, 1]))
    use_lin = bool(T0[b, 0] > 0.5 and T1[b, 0] > 0.5)
    k0 = k1 = np.int64(0)
    cs0 = cw0 = ex0 = cs1 = cw1 = ex1 = 0.0
    if use_lin:
        lin0 = lin_slot_from_packed(T0, b, pd0, pm0, pe0)
        lin1 = lin_slot_from_packed(T1, b, pd1, pm1, pe1)
        k0, cs0, cw0, ex0 = lin0.kind, lin0.c_stay, lin0.c_swap, lin0.exit_w
        k1, cs1, cw1, ex1 = lin1.kind, lin1.c_stay, lin1.c_swap, lin1.exit_w
    if use_lin and G == 2:
        m_0, m_1 = _slice_max_2g(nxt)
        t00, t01, t10, t11 = TGb[0, 0], TGb[0, 1], TGb[1, 0], TGb[1, 1]
        lin_gauge, tg_max = _lin_gauge_safe(m_0, m_1, t00, t01, t10, t11)
        if lin_gauge:
            if m_0 <= _NEG_GUARD and m_1 <= _NEG_GUARD:
                _fill_slice_2g(out, NEG)
                return
            shift, k00, k10, k01, k11 = _gauge_lin_weights(m_0, m_1, t00, t01, t10, t11, tg_max)
            s0_lin = LinSlot(k0, cs0, cw0, ex0, pd0, pm0, pe0)
            s1_lin = LinSlot(k1, cs1, cw1, ex1, pd1, pm1, pe1)
            # By linearity of the adjoint transition, transform g=0 and g=1 once each then mix 2x2.
            if m_0 > _NEG_GUARD:
                _exp_slice_g(nxt, np.int64(0), m_0, buf0)
                step_lin_bwd_2d(buf0, buf1, buf2, col_a, col_b, S, s0_lin, s1_lin)
                for r0 in range(n0):
                    for r1 in range(n1):
                        out[r0, r1, 0] = buf2[r0, r1]
            else:
                _fill_slice_g(out, np.int64(0), 0.0)
            if m_1 > _NEG_GUARD:
                _exp_slice_g(nxt, np.int64(1), m_1, buf0)
                step_lin_bwd_2d(buf0, buf1, buf2, col_a, col_b, S, s0_lin, s1_lin)
                for r0 in range(n0):
                    for r1 in range(n1):
                        o0, o1 = _mix_gauge_lin_pair(out[r0, r1, 0], buf2[r0, r1], k00, k10, k01, k11, shift)
                        out[r0, r1, 0] = o0
                        out[r0, r1, 1] = o1
            else:
                for r0 in range(n0):
                    for r1 in range(n1):
                        o0, o1 = _mix_gauge_lin_pair(out[r0, r1, 0], 0.0, k00, k10, k01, k11, shift)
                        out[r0, r1, 0] = o0
                        out[r0, r1, 1] = o1
            return
    for h in range(G):
        m_h = NEG
        if G == 1:
            for s0 in range(n0):
                for s1 in range(n1):
                    v = nxt[s0, s1, 0]
                    buf0[s0, s1] = v
                    if v > m_h:
                        m_h = v
        else:
            th0, th1 = TGb[h, 0], TGb[h, 1]
            for s0 in range(n0):
                for s1 in range(n1):
                    v = log_add(guarded_add(nxt[s0, s1, 0], th0, _NEG_GUARD), guarded_add(nxt[s0, s1, 1], th1, _NEG_GUARD))
                    buf0[s0, s1] = v
                    if v > m_h:
                        m_h = v
        if m_h <= _NEG_GUARD:
            _fill_slice_g(out, np.int64(h), NEG)
            continue
        if use_lin:
            for s0 in range(n0):
                for s1 in range(n1):
                    d = buf0[s0, s1] - m_h
                    buf0[s0, s1] = math.exp(d) if d > -745.0 else 0.0
            s0_lin = LinSlot(k0, cs0, cw0, ex0, pd0, pm0, pe0)
            s1_lin = LinSlot(k1, cs1, cw1, ex1, pd1, pm1, pe1)
            step_lin_bwd_2d(buf0, buf1, buf2, col_a, col_b, S, s0_lin, s1_lin)
            for r0 in range(n0):
                for r1 in range(n1):
                    v = buf2[r0, r1]
                    out[r0, r1, h] = m_h + math.log(v) if v > 0.0 else NEG
        else:
            log0 = log_slot_from_packed(T0, b)
            log1 = log_slot_from_packed(T1, b)
            step_log_bwd_2d(buf0, buf1, buf2, pref, ubuf, S, log0, log1, _NEG_GUARD)
            for r0 in range(n0):
                for r1 in range(n1):
                    out[r0, r1, h] = buf2[r0, r1]

@kernel(overloads=_OVERLOADS["_normalize_bin_posterior"], cache=True, nogil=True)
def _normalize_bin_posterior(alpha_b, beta_b, post_b):
    """Sum gauges and normalise one bin's log messages alpha_b + beta_b into post_b[s0, s1] with POSTERIOR_LOG_FLOOR."""
    n0, n1, G = alpha_b.shape
    m_max = NEG
    for s0 in range(n0):
        for s1 in range(n1):
            for g in range(G):
                v = alpha_b[s0, s1, g] + beta_b[s0, s1, g]
                if v > m_max:
                    m_max = v
    if not (m_max > _NEG_GUARD):
        for s0 in range(n0):
            for s1 in range(n1):
                post_b[s0, s1] = 0.0
        return
    total = 0.0
    has_border = False
    border = POSTERIOR_LOG_FLOOR + 12.0
    for s0 in range(n0):
        for s1 in range(n1):
            acc = 0.0
            for g in range(G):
                d = (alpha_b[s0, s1, g] + beta_b[s0, s1, g]) - m_max
                if d > POSTERIOR_LOG_FLOOR:
                    w = math.exp(d)
                    acc += w
                    total += w
                    if d <= border:
                        has_border = True
            post_b[s0, s1] = acc
    inv_total = 1.0 / total
    if not has_border:
        for s0 in range(n0):
            for s1 in range(n1):
                post_b[s0, s1] *= inv_total
    else:
        z = m_max + math.log(total)
        for s0 in range(n0):
            for s1 in range(n1):
                acc = 0.0
                for g in range(G):
                    v = alpha_b[s0, s1, g] + beta_b[s0, s1, g]
                    if v - z > POSTERIOR_LOG_FLOOR:
                        acc += math.exp(v - m_max) * inv_total
                post_b[s0, s1] = acc


@kernel(overloads=_OVERLOADS["forward_backward"], cache=True, nogil=True)
def forward_backward(em, T0, T1, TG, anchor_bin, anchor_mask):
    """Posteriors post[b, s0, s1] (gauge summed) using O(sqrt(B)) forward checkpointing (A36-03).

    If anchor_bin >= 0, the state at that bin is restricted to anchor_mask[s0, s1] (True = allowed).
    The gauge starts at 0, as in the Viterbi block. Forward messages are checkpointed every
    stride = max(1, isqrt(B)) bins and recomputed over <= stride segments during the backward pass,
    cutting workspace memory from O(B * n0 * n1 * G) to O(sqrt(B) * n0 * n1 * G) with exact parity.
    """
    B, n0, n1, G = em.shape
    post = np.zeros((B, n0, n1))
    if B == 0:
        return post
    S = int(T0[0, 1])
    stride = int(math.sqrt(float(B)))
    if stride < 1:
        stride = 1
    n_chk = (B + stride - 1) // stride
    chk = np.full((n_chk, n0, n1, G), NEG)
    cur_a = np.full((n0, n1, G), NEG)
    next_a = np.empty((n0, n1, G))
    for s0 in range(n0):
        for s1 in range(n1):
            v = em[0, s0, s1, 0]
            if anchor_bin == 0 and not anchor_mask[s0, s1]:
                v = NEG
            chk[0, s0, s1, 0] = v
            cur_a[s0, s1, 0] = v
    ws = _alloc_step_workspace(n0, n1, G, S)
    step = ws.step
    for b in range(1, B):
        _step_fwd_into(cur_a, T0, T1, TG[b], b, G, step, ws)
        save_chk = (b % stride) == 0
        ci = b // stride
        for s0 in range(n0):
            for s1 in range(n1):
                masked = b == anchor_bin and not anchor_mask[s0, s1]
                for g in range(G):
                    v = NEG if masked else (step[s0, s1, g] + em[b, s0, s1, g])
                    next_a[s0, s1, g] = v
                    if save_chk:
                        chk[ci, s0, s1, g] = v
        cur_a, next_a = next_a, cur_a
    # Stream backward one <= stride segment at a time with a single [n0, n1, G] beta_cur slice.
    seg = np.empty((stride, n0, n1, G))
    beta_cur = np.zeros((n0, n1, G))
    nxt = step
    for ci in range(n_chk - 1, -1, -1):
        seg_lo = ci * stride
        seg_hi = seg_lo + stride
        if seg_hi > B:
            seg_hi = B
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    seg[0, s0, s1, g] = chk[ci, s0, s1, g]
        for b in range(seg_lo + 1, seg_hi):
            off = b - seg_lo
            _step_fwd_into(seg[off - 1], T0, T1, TG[b], b, G, step, ws)
            for s0 in range(n0):
                for s1 in range(n1):
                    masked = b == anchor_bin and not anchor_mask[s0, s1]
                    for g in range(G):
                        seg[off, s0, s1, g] = NEG if masked else (step[s0, s1, g] + em[b, s0, s1, g])
        for b in range(seg_hi - 1, seg_lo - 1, -1):
            _normalize_bin_posterior(seg[b - seg_lo], beta_cur, post[b])
            if b == 0:
                break
            for s0 in range(n0):
                for s1 in range(n1):
                    masked = b == anchor_bin and not anchor_mask[s0, s1]
                    for g in range(G):
                        nxt[s0, s1, g] = NEG if masked else (beta_cur[s0, s1, g] + em[b, s0, s1, g])
            _step_bwd_into(nxt, T0, T1, TG[b], b, G, beta_cur, ws)
    return post


@kernel(overloads=_OVERLOADS["posterior_bins"], cache=True, nogil=True)
def posterior_bins(alpha, beta):
    """Posteriors post[b, s0, s1] (gauge summed) of the bins whose forward and backward messages are alpha[b] and
    beta[b] ([m, n0, n1, G] each); every bin is normalised by its own total."""
    B, n0, n1, _ = alpha.shape
    post = np.zeros((B, n0, n1))
    for b in range(B):
        _normalize_bin_posterior(alpha[b], beta[b], post[b])
    return post


# The chain restricted at one bin shares most of its messages with the unrestricted chain: the restriction acts on the
# state at the anchor bin only, so alpha before the anchor and beta at and after it are the unrestricted ones. The four
# kernels below give the others where they are needed, by the recursion of forward_backward (the same operations in
# the same order: the posteriors assembled from them are those of forward_backward with that anchor).
@kernel(overloads=_OVERLOADS["chain_messages"], cache=True, nogil=True)
def chain_messages(em, T0, T1, TG):
    """(alpha, beta), [B, n0, n1, G] each: the forward and backward messages of the unrestricted chain
    (forward_backward's, anchor_bin = -1). The gauge starts at 0."""
    B, n0, n1, G = em.shape
    alpha = np.empty((B, n0, n1, G))
    beta = np.empty((B, n0, n1, G))
    if B == 0:
        return alpha, beta
    S = int(T0[0, 1])
    for s0 in range(n0):
        for s1 in range(n1):
            alpha[0, s0, s1, 0] = em[0, s0, s1, 0]
            if G == 2:
                alpha[0, s0, s1, 1] = NEG
    ws = _alloc_step_workspace(n0, n1, G, S)
    step = ws.step
    for b in range(1, B):
        _step_fwd_into(alpha[b - 1], T0, T1, TG[b], b, G, step, ws)
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    alpha[b, s0, s1, g] = step[s0, s1, g] + em[b, s0, s1, g]
    for s0 in range(n0):
        for s1 in range(n1):
            for g in range(G):
                beta[B - 1, s0, s1, g] = 0.0
    nxt = step
    for b in range(B - 2, -1, -1):
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    nxt[s0, s1, g] = beta[b + 1, s0, s1, g] + em[b + 1, s0, s1, g]
        _step_bwd_into(nxt, T0, T1, TG[b + 1], b + 1, G, beta[b], ws)
    return alpha, beta


@kernel(overloads=_OVERLOADS["restricted"], cache=True, nogil=True)
def restricted(state, anchor_mask):
    """The forward message ``state`` [n0, n1, G] of a bin with every (s0, s1) outside anchor_mask made impossible:
    alpha at the anchor bin of the chain restricted there."""
    n0, n1, G = state.shape
    out = state.copy()
    for s0 in range(n0):
        for s1 in range(n1):
            if not anchor_mask[s0, s1]:
                for g in range(G):
                    out[s0, s1, g] = NEG
    return out


@kernel(overloads=_OVERLOADS["forward_from"], cache=True, nogil=True)
def forward_from(prev, em, T0, T1, TG, lo, hi):
    """alpha [hi - lo, n0, n1, G] of the bins [lo, hi), continuing the forward recursion from prev = alpha[lo - 1]."""
    n0, n1, G = prev.shape
    out = np.empty((hi - lo, n0, n1, G))
    if hi <= lo:
        return out
    S = int(T0[0, 1])
    ws = _alloc_step_workspace(n0, n1, G, S)
    step = ws.step
    last = prev
    for b in range(lo, hi):
        _step_fwd_into(last, T0, T1, TG[b], b, G, step, ws)
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    out[b - lo, s0, s1, g] = step[s0, s1, g] + em[b, s0, s1, g]
        last = out[b - lo]
    return out


@kernel(overloads=_OVERLOADS["backward_to"], cache=True, nogil=True)
def backward_to(beta_anchor, em, T0, T1, TG, lo, anchor, anchor_mask):
    """beta [anchor - lo, n0, n1, G] of the bins [lo, anchor) of the chain whose state at ``anchor`` is restricted to
    anchor_mask, from beta_anchor = beta at the anchor bin (the unrestricted chain's)."""
    n0, n1, G = beta_anchor.shape
    out = np.empty((anchor - lo, n0, n1, G))
    if anchor <= lo:
        return out
    S = int(T0[0, 1])
    ws = _alloc_step_workspace(n0, n1, G, S)
    nxt = ws.step
    for b in range(anchor - 1, lo - 1, -1):
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    if b + 1 == anchor:
                        v = beta_anchor[s0, s1, g] + em[anchor, s0, s1, g]
                        if not anchor_mask[s0, s1]:
                            v = NEG
                    else:
                        v = out[b + 1 - lo, s0, s1, g] + em[b + 1, s0, s1, g]
                    nxt[s0, s1, g] = v
        _step_bwd_into(nxt, T0, T1, TG[b + 1], b + 1, G, out[b - lo], ws)
    return out


_PAIR_MASS_FLOOR = 1e-15
# Tile size for unsorted site_bin inputs in site_posteriors (128 KiB/worker, ~9.5 MiB at 76 threads);
# monotonic inputs (all production calls) stream directly with a single-bin buffer (O(S^2), ~23 KiB/worker).
_SITE_CSR_UNSORTED_TILE = 16_384


@kernel(overloads=_OVERLOADS["_flip_pair"], cache=True, inline="always", nogil=True)
def _flip_pair(f1x, f1y, e, a, a2, q0, q1, q2, g0, g1, g2, weight, out, i, t0, t1, t2, has_misread):
    """Adds weight x the ordered allele posterior of one label pair (P(homologue 0 carries allele 1) = f1x, homologue
    1: f1y), with independent per-homologue flips, given the site's reads to out[:, i] (site_posteriors' law: each
    homologue departs independently with e = 1 - sqrt(1 - epsilon) to an allele drawn from the site's cohort ALT
    frequency q2 + q1 / 2, so the pair departs with probability epsilon)."""
    pi1 = q2 + 0.5 * q1
    pi0 = 1.0 - pi1
    h00 = a * (1.0 - f1x) + e * pi0
    h01 = a * f1x + e * pi1
    h10 = a * (1.0 - f1y) + e * pi0
    h11 = a * f1y + e * pi1
    if not has_misread:
        w00 = h00 * h10 * g0
        w01 = h00 * h11 * g1
        w10 = h01 * h10 * g1
        w11 = h01 * h11 * g2
    else:
        # The part where neither homologue departs reads through the misread channel; any departure, the raw
        # likelihoods (as for the pair-level law it replaces).
        l00 = a2 * (1.0 - f1x) * (1.0 - f1y)
        l01 = a2 * (1.0 - f1x) * f1y
        l10 = a2 * f1x * (1.0 - f1y)
        l11 = a2 * f1x * f1y
        w00 = l00 * t0 + (h00 * h10 - l00) * g0
        w01 = l01 * t1 + (h00 * h11 - l01) * g1
        w10 = l10 * t1 + (h01 * h10 - l10) * g1
        w11 = l11 * t2 + (h01 * h11 - l11) * g2
    z = w00 + w01 + w10 + w11
    if z <= 0.0:
        return
    f = weight / z
    out[0, i] += f * w00
    out[1, i] += f * w01
    out[2, i] += f * w10
    out[3, i] += f * w11


@kernel(overloads=_OVERLOADS["site_posteriors"], cache=True, nogil=True)
def site_posteriors(P, site_bin, alleles, gl, cohort, epsilon, flips, own_state, own_flip, allele_misread=0.0):
    """float64 [4, m]: ordered allele posteriors (00, 01, 10, 11) of each site under the release's site model.

    Given the bin's ordered label pair (x, y) (posterior P [B, S, S]) with panel alleles a_x, a_y (alleles [S, m]; a
    pair with an unknown allele, -1, contributes to none, so its mass leaves the call undecided), the sample's ordered
    alleles (u, v) have probability h_x(u) h_y(v), h_x(u) = (1 - e) f_x(u) + e pi(u): each homologue carries its
    label's panel allele except for a flip of that allele with probability d_x (f_x(a_x) = 1 - d_x,
    f_x(1 - a_x) = d_x: the capped empirical-Bayes per-copy uncertainty conditional on the fitted carriers and panel,
    allele_evidence.py), and each homologue departs independently with e = 1 - sqrt(1 - epsilon) to an allele drawn from
    the site's cohort ALT frequency pi(1) = q2 + q1 / 2 (cohort [m, 3]), so the pair departs with probability epsilon
    (the run's outlier rate, estimated at the painting calibration; science.shared.observation). A departure is a label
    error shorter than a bin, a conversion or a mutation on one homologue, or a read artefact that changes no allele;
    each touches one homologue, so a heterozygote whose reads and labels agree has the wrong orientation only through
    two departures (about (epsilon / 2)^2 pq). A pair-level redraw with random orientation (until 4.31) put a floor of
    about epsilon pq on the wrong orientation of every heterozygote and made the phase posterior conservative on short
    reads (misphasing ~1e-6 where it claimed up to 1e-2; lab432). The site likelihoods gl are the raw ones:
    the release's ordered numerators carry the mixture themselves, so the posterior is that of the actual alleles. d_x is flips[x, i], except
    for the labels of the sample's own MAP pair at the site (own_state [2, m], -1 none), which take own_flip [2, m]
    (their flips with the sample's direct own likelihood term removed). The selected allele determines the cap.
    The copies flip independently per homologue, including (x, x); this is not exact integration over one shared
    latent allele. Carrier and panel selection are not integrated out, and this is not a cross-fitted refit.
    With every d = 0 the selected panel alleles have no flip uncertainty. The sample's own
    site likelihood gl [m, 3] (P(reads | genotype), flat where unobserved) weighs the four ordered states given each
    pair, normalised per pair; the direct own term enters here, while indirect selection dependence remains:
    out[:, i] = sum over known pairs of
    P[b, x, y] P(alleles | x, y, reads).
    A pair's normalised posterior depends only on its two homologues' allele-1 probabilities, so pairs are summed by
    them before normalising: pairs of two labels without a flip by their allele pattern (four normalisations per
    site), pairs with one flipped label by that label and the other's allele (two per flipped label and side), and
    only pairs of two flipped labels one by one. Tail pairs with mass <= 1e-15 are pruned per bin (total omitted
    mass <= S^2 * 1e-15 < 1e-12 even at K = 30; A29-P02).
    """
    S = P.shape[1]
    m = site_bin.shape[0]
    out = np.zeros((4, m))
    if m == 0 or S == 0:
        return out
    is_inc = True
    is_dec = True
    prev_b = site_bin[0]
    for i in range(1, m):
        b = site_bin[i]
        if b < prev_b:
            is_inc = False
        elif b > prev_b:
            is_dec = False
        prev_b = b
    direct = is_inc or is_dec
    # Stream with a single reusable per-bin compact buffer (~30 KiB/worker at K=30).
    nz_u = np.empty(S * S, dtype=np.int64)
    nz_v = np.empty(S * S, dtype=np.int64)
    nz_p = np.empty(S * S, dtype=np.float64)
    act_states = np.empty(S, dtype=np.int64)
    state_pos = np.empty(S, dtype=np.int64)
    P_act = np.empty((S, S), dtype=np.float64)
    P_fl = np.empty((S, S), dtype=np.float64)
    al_loc = np.empty(S, dtype=np.int8)
    fl_loc = np.empty(S, dtype=np.float64)
    idx0 = np.empty(S, dtype=np.int64)
    idx1 = np.empty(S, dtype=np.int64)
    fl_idx = np.empty(S, dtype=np.int64)
    f0_arr = np.empty(S, dtype=np.float64)
    f1_arr = np.empty(S, dtype=np.float64)
    hy0 = np.empty(S, dtype=np.float64)
    hy1 = np.empty(S, dtype=np.float64)
    r0 = np.empty(S, dtype=np.float64)
    r1 = np.empty(S, dtype=np.float64)
    row_sum = np.empty(S, dtype=np.float64)
    col_sum = np.empty(S, dtype=np.float64)
    f_buf = np.empty(S, dtype=np.float64)
    tile_cap = 64
    al_tile = np.empty((tile_cap, S), dtype=np.int8)
    fl_tile = np.empty((tile_cap, S), dtype=np.float64)
    tile_lo = np.int64(0)
    tile_hi = np.int64(0)
    tile_b = np.int64(-1)
    mass = np.zeros(4)
    side0 = np.zeros((S, 2))  # flipped label on homologue 0, mass by homologue 1's allele
    side1 = np.zeros((S, 2))  # flipped label on homologue 1, mass by homologue 0's allele
    e = 1.0 - math.sqrt(1.0 - epsilon)
    a = 1.0 - e
    a2 = a * a
    has_misread = allele_misread != 0.0
    seg_step = m if direct else _SITE_CSR_UNSORTED_TILE
    cur_b = -1
    nnz = 0
    n_act = 0
    use_dense = False
    is_sym = False
    p_bin_sum = 0.0
    empty_order = np.empty(0, dtype=np.int64)
    for seg_lo in range(0, m, seg_step):
        seg_hi = seg_lo + seg_step
        if seg_hi > m:
            seg_hi = m
        seg_len = seg_hi - seg_lo
        order = empty_order if direct else np.argsort(site_bin[seg_lo:seg_hi], kind="mergesort")
        for t_idx in range(seg_len):
            i = seg_lo + (t_idx if direct else order[t_idx])
            b = site_bin[i]
            if b != cur_b:
                cur_b = b
                for x in range(S):
                    state_pos[x] = -1
                nnz = 0
                p_bin_sum = 0.0
                for x in range(S):
                    for y in range(S):
                        p = P[b, x, y]
                        if p > _PAIR_MASS_FLOOR:
                            nz_u[nnz] = x
                            nz_v[nnz] = y
                            nz_p[nnz] = p
                            nnz += 1
                            p_bin_sum += p
                            state_pos[x] = 0
                            state_pos[y] = 0
                n_act = 0
                for x in range(S):
                    if state_pos[x] == 0:
                        state_pos[x] = n_act
                        act_states[n_act] = x
                        n_act += 1
                use_dense = nnz > 2 * n_act
                if use_dense:
                    for u in range(n_act):
                        row_sum[u] = 0.0
                        col_sum[u] = 0.0
                        for v in range(n_act):
                            P_act[u, v] = 0.0
                    for idx in range(nnz):
                        su = state_pos[nz_u[idx]]
                        sv = state_pos[nz_v[idx]]
                        pv = nz_p[idx]
                        P_act[su, sv] = pv
                        row_sum[su] += pv
                        col_sum[sv] += pv
                    is_sym = True
                    for u in range(n_act):
                        for v in range(u + 1, n_act):
                            if P_act[u, v] != P_act[v, u]:
                                is_sym = False
                                break
                        if not is_sym:
                            break
                else:
                    for idx in range(nnz):
                        nz_u[idx] = state_pos[nz_u[idx]]
                        nz_v[idx] = state_pos[nz_v[idx]]
                tile_hi = np.int64(0)
                tile_b = np.int64(-1)
            if nnz == 0:
                continue
            mass[0] = 0.0
            mass[1] = 0.0
            mass[2] = 0.0
            mass[3] = 0.0
            g0 = float(gl[i, 0])
            g1 = float(gl[i, 1])
            g2 = float(gl[i, 2])
            if has_misread:
                t0, t1, t2 = misread_unordered(g0, g1, g2, allele_misread)
            else:
                t0, t1, t2 = g0, g1, g2
            q0 = cohort[i, 0]
            q1 = cohort[i, 1]
            q2 = cohort[i, 2]
            any_flip = False
            if direct and use_dense:
                if b != tile_b or i < tile_lo or i >= tile_hi:
                    tile_b = b
                    tile_lo = i
                    lim = i + tile_cap
                    if lim > seg_hi:
                        lim = seg_hi
                    k_end = i + 1
                    while k_end < lim and site_bin[k_end] == b:
                        k_end += 1
                    tile_hi = k_end
                    nt = tile_hi - tile_lo
                    for ap in range(n_act):
                        u = act_states[ap]
                        for k_t in range(nt):
                            al_tile[k_t, ap] = alleles[u, tile_lo + k_t]
                            fl_tile[k_t, ap] = flips[u, tile_lo + k_t]
                k_loc = i - tile_lo
                for ap in range(n_act):
                    al_loc[ap] = al_tile[k_loc, ap]
                    fu = fl_tile[k_loc, ap]
                    fl_loc[ap] = fu
                    if fu != 0.0:
                        any_flip = True
            else:
                for ap in range(n_act):
                    u = act_states[ap]
                    al_loc[ap] = alleles[u, i]
                    fu = flips[u, i]
                    fl_loc[ap] = fu
                    if fu != 0.0:
                        any_flip = True
            for t in range(2):
                os_u = own_state[t, i]
                if os_u >= 0:
                    pos = state_pos[os_u]
                    if pos >= 0:
                        fu = own_flip[t, i]
                        fl_loc[pos] = fu
                        if fu != 0.0:
                            any_flip = True
            if not any_flip:
                if not use_dense:
                    for idx in range(nnz):
                        ax = al_loc[nz_u[idx]]
                        if ax < 0:
                            continue
                        ay = al_loc[nz_v[idx]]
                        if ay < 0:
                            continue
                        mass[2 * ax + ay] += nz_p[idx]
                else:
                    n0 = 0
                    n1 = 0
                    for u in range(n_act):
                        au = al_loc[u]
                        if au == 0:
                            idx0[n0] = u
                            n0 += 1
                        elif au == 1:
                            idx1[n1] = u
                            n1 += 1
                    if n0 == 0 and n1 == 0:
                        continue
                    elif n0 == n_act:
                        mass[0] = p_bin_sum
                    elif n1 == n_act:
                        mass[3] = p_bin_sum
                    elif n0 + n1 == n_act:
                        # No missing alleles: contract only the smaller of (idx0, idx1) and recover the
                        # remaining three quadrants from precomputed row_sum / col_sum in O(|S_min|^2).
                        if n1 <= n0:
                            r_s = 0.0
                            c_s = 0.0
                            m11 = 0.0
                            for k in range(n1):
                                u = idx1[k]
                                r_s += row_sum[u]
                                c_s += col_sum[u]
                                for j_k in range(n1):
                                    m11 += P_act[u, idx1[j_k]]
                            m10 = r_s - m11
                            m01 = c_s - m11
                            m00 = (p_bin_sum - r_s) - m01
                            mass[0] = m00 if m00 > 0.0 else 0.0
                            mass[1] = m01 if m01 > 0.0 else 0.0
                            mass[2] = m10 if m10 > 0.0 else 0.0
                            mass[3] = m11
                        else:
                            r_s = 0.0
                            c_s = 0.0
                            m00 = 0.0
                            for k in range(n0):
                                u = idx0[k]
                                r_s += row_sum[u]
                                c_s += col_sum[u]
                                for j_k in range(n0):
                                    m00 += P_act[u, idx0[j_k]]
                            m01 = r_s - m00
                            m10 = c_s - m00
                            m11 = (p_bin_sum - r_s) - m10
                            mass[0] = m00
                            mass[1] = m01 if m01 > 0.0 else 0.0
                            mass[2] = m10 if m10 > 0.0 else 0.0
                            mass[3] = m11 if m11 > 0.0 else 0.0
                    else:
                        if n0 > 0:
                            for v in range(n_act):
                                r0[v] = 0.0
                            for k in range(n0):
                                u = idx0[k]
                                for v in range(n_act):
                                    r0[v] += P_act[u, v]
                            m00 = 0.0
                            for k in range(n0):
                                m00 += r0[idx0[k]]
                            m01 = 0.0
                            for k in range(n1):
                                m01 += r0[idx1[k]]
                            mass[0] = m00
                            mass[1] = m01
                        if n1 > 0:
                            for v in range(n_act):
                                r1[v] = 0.0
                            for k in range(n1):
                                u = idx1[k]
                                for v in range(n_act):
                                    r1[v] += P_act[u, v]
                            m10 = 0.0
                            for k in range(n0):
                                m10 += r1[idx0[k]]
                            m11 = 0.0
                            for k in range(n1):
                                m11 += r1[idx1[k]]
                            mass[2] = m10
                            mass[3] = m11
            elif not use_dense:
                for ap in range(n_act):
                    side0[ap, 0] = 0.0
                    side0[ap, 1] = 0.0
                    side1[ap, 0] = 0.0
                    side1[ap, 1] = 0.0
                for idx in range(nnz):
                    u = nz_u[idx]
                    ax = al_loc[u]
                    if ax < 0:
                        continue
                    v = nz_v[idx]
                    ay = al_loc[v]
                    if ay < 0:
                        continue
                    dx = fl_loc[u]
                    dy = fl_loc[v]
                    p = nz_p[idx]
                    if dx == 0.0:
                        if dy == 0.0:
                            mass[2 * ax + ay] += p
                        else:
                            side1[v, ax] += p
                    elif dy == 0.0:
                        side0[u, ay] += p
                    else:
                        _flip_pair(
                            dx if ax == 0 else 1.0 - dx, dy if ay == 0 else 1.0 - dy,
                            e, a, a2, q0, q1, q2, g0, g1, g2, p, out, i, t0, t1, t2, has_misread,
                        )
                for u in range(n_act):
                    dx = fl_loc[u]
                    au = al_loc[u]
                    if dx == 0.0 or au < 0:
                        continue
                    f1 = dx if au == 0 else 1.0 - dx
                    for c in range(2):
                        if side0[u, c] != 0.0:
                            _flip_pair(f1, float(c), e, a, a2, q0, q1, q2, g0, g1, g2, side0[u, c], out, i, t0, t1, t2, has_misread)
                        if side1[u, c] != 0.0:
                            _flip_pair(float(c), f1, e, a, a2, q0, q1, q2, g0, g1, g2, side1[u, c], out, i, t0, t1, t2, has_misread)
            else:
                pi1 = q2 + 0.5 * q1
                pi0 = 1.0 - pi1
                e_pi0 = e * pi0
                e_pi1 = e * pi1
                n0 = 0
                n1 = 0
                n_fl = 0
                for u in range(n_act):
                    au = al_loc[u]
                    if au < 0:
                        continue
                    du = fl_loc[u]
                    if du == 0.0:
                        if au == 0:
                            idx0[n0] = u
                            n0 += 1
                        else:
                            idx1[n1] = u
                            n1 += 1
                    else:
                        f1u = du if au == 0 else 1.0 - du
                        f0u = 1.0 - f1u
                        fl_idx[n_fl] = u
                        f0_arr[n_fl] = f0u
                        f1_arr[n_fl] = f1u
                        hy0[n_fl] = a * f0u + e_pi0
                        hy1[n_fl] = a * f1u + e_pi1
                        n_fl += 1
                if n0 > 0 or n1 > 0:
                    for v in range(n_act):
                        r0[v] = 0.0
                        r1[v] = 0.0
                    for k in range(n0):
                        u = idx0[k]
                        for v in range(n_act):
                            r0[v] += P_act[u, v]
                    for k in range(n1):
                        u = idx1[k]
                        for v in range(n_act):
                            r1[v] += P_act[u, v]
                    m00 = 0.0
                    m01 = 0.0
                    m10 = 0.0
                    m11 = 0.0
                    for k in range(n0):
                        m00 += r0[idx0[k]]
                        m10 += r1[idx0[k]]
                    for k in range(n1):
                        m01 += r0[idx1[k]]
                        m11 += r1[idx1[k]]
                    mass[0] = m00
                    mass[1] = m01
                    mass[2] = m10
                    mass[3] = m11
                    for k in range(n_fl):
                        v = fl_idx[k]
                        f1v = f1_arr[k]
                        s10 = r0[v]
                        s11 = r1[v]
                        if is_sym:
                            s00 = s10
                            s01 = s11
                        else:
                            s00 = 0.0
                            for j in range(n0):
                                s00 += P_act[v, idx0[j]]
                            s01 = 0.0
                            for j in range(n1):
                                s01 += P_act[v, idx1[j]]
                        if s00 != 0.0:
                            _flip_pair(f1v, 0.0, e, a, a2, q0, q1, q2, g0, g1, g2, s00, out, i, t0, t1, t2, has_misread)
                        if s01 != 0.0:
                            _flip_pair(f1v, 1.0, e, a, a2, q0, q1, q2, g0, g1, g2, s01, out, i, t0, t1, t2, has_misread)
                        if s10 != 0.0:
                            _flip_pair(0.0, f1v, e, a, a2, q0, q1, q2, g0, g1, g2, s10, out, i, t0, t1, t2, has_misread)
                        if s11 != 0.0:
                            _flip_pair(1.0, f1v, e, a, a2, q0, q1, q2, g0, g1, g2, s11, out, i, t0, t1, t2, has_misread)
                if n_fl > 0:
                    all_fl = n_fl == n_act
                    if not all_fl:
                        for u in range(n_fl):
                            ru = fl_idx[u]
                            for v in range(n_fl):
                                P_fl[u, v] = P_act[ru, fl_idx[v]]
                    Pm = P_act if all_fl else P_fl
                    o0 = 0.0
                    o1 = 0.0
                    o2 = 0.0
                    o3 = 0.0
                    if not has_misread:
                        for u in range(n_fl):
                            c00 = hy0[u] * g0
                            c01 = hy0[u] * g1
                            c10 = hy1[u] * g1
                            c11 = hy1[u] * g2
                            sy0 = c00 + c10
                            sy1 = c01 + c11
                            z_min_u = sy0 if sy0 <= sy1 else sy1
                            if is_sym:
                                p_d = Pm[u, u]
                                if p_d > 0.0:
                                    y0 = hy0[u]
                                    y1 = hy1[u]
                                    z = sy0 * y0 + sy1 * y1
                                    if z > 0.0:
                                        f = p_d / z
                                        o0 += f * c00 * y0
                                        o1 += f * c01 * y1
                                        o2 += f * c10 * y0
                                        o3 += f * c11 * y1
                                if z_min_u > 1e-300:
                                    for v in range(u + 1, n_fl):
                                        f_buf[v] = Pm[u, v] / (sy0 * hy0[v] + sy1 * hy1[v])
                                    s0_u = 0.0
                                    s1_u = 0.0
                                    for v in range(u + 1, n_fl):
                                        fv = f_buf[v]
                                        s0_u += fv * hy0[v]
                                        s1_u += fv * hy1[v]
                                else:
                                    s0_u = 0.0
                                    s1_u = 0.0
                                    for v in range(u + 1, n_fl):
                                        y0 = hy0[v]
                                        y1 = hy1[v]
                                        z = sy0 * y0 + sy1 * y1
                                        f = Pm[u, v] / z if z > 0.0 else 0.0
                                        s0_u += f * y0
                                        s1_u += f * y1
                                o0 += 2.0 * c00 * s0_u
                                o3 += 2.0 * c11 * s1_u
                                d_het = c01 * s1_u + c10 * s0_u
                                o1 += d_het
                                o2 += d_het
                            else:
                                if z_min_u > 1e-300:
                                    for v in range(n_fl):
                                        f_buf[v] = Pm[u, v] / (sy0 * hy0[v] + sy1 * hy1[v])
                                    s0a = 0.0
                                    s0b = 0.0
                                    s1a = 0.0
                                    s1b = 0.0
                                    v = 0
                                    lim2 = n_fl - 1
                                    while v < lim2:
                                        fa = f_buf[v]
                                        fb = f_buf[v + 1]
                                        s0a += fa * hy0[v]
                                        s0b += fb * hy0[v + 1]
                                        s1a += fa * hy1[v]
                                        s1b += fb * hy1[v + 1]
                                        v += 2
                                    if v < n_fl:
                                        fa = f_buf[v]
                                        s0a += fa * hy0[v]
                                        s1a += fa * hy1[v]
                                    s0_u = s0a + s0b
                                    s1_u = s1a + s1b
                                else:
                                    s0_u = 0.0
                                    s1_u = 0.0
                                    for v in range(n_fl):
                                        y0 = hy0[v]
                                        y1 = hy1[v]
                                        z = sy0 * y0 + sy1 * y1
                                        f = Pm[u, v] / z if z > 0.0 else 0.0
                                        s0_u += f * y0
                                        s1_u += f * y1
                                o0 += c00 * s0_u
                                o1 += c01 * s1_u
                                o2 += c10 * s0_u
                                o3 += c11 * s1_u
                    else:
                        ea_g0 = e_pi0 * a * g0
                        ea_g1_0 = e_pi0 * a * g1
                        ea_g1_1 = e_pi1 * a * g1
                        ea_g2 = e_pi1 * a * g2
                        for u in range(n_fl):
                            fx0 = f0_arr[u]
                            fx1 = f1_arr[u]
                            h00 = hy0[u]
                            h01 = hy1[u]
                            A00 = a2 * fx0 * t0 + ea_g0
                            B00 = h00 * e_pi0 * g0
                            A01 = a2 * fx0 * t1 + ea_g1_0
                            B01 = h00 * e_pi1 * g1
                            A10 = a2 * fx1 * t1 + ea_g1_1
                            B10 = h01 * e_pi0 * g1
                            A11 = a2 * fx1 * t2 + ea_g2
                            B11 = h01 * e_pi1 * g2
                            sz0 = A00 + A10
                            sz1 = A01 + A11
                            szc = (B00 + B01) + (B10 + B11)
                            z_min_u = (sz0 if sz0 <= sz1 else sz1) + szc
                            if is_sym:
                                p_d = Pm[u, u]
                                if p_d > 0.0:
                                    fy0 = fx0
                                    fy1 = fx1
                                    z = sz0 * fy0 + sz1 * fy1 + szc
                                    if z > 0.0:
                                        f = p_d / z
                                        o0 += f * (A00 * fy0 + B00)
                                        o1 += f * (A01 * fy1 + B01)
                                        o2 += f * (A10 * fy0 + B10)
                                        o3 += f * (A11 * fy1 + B11)
                                if z_min_u > 1e-300:
                                    for v in range(u + 1, n_fl):
                                        f_buf[v] = Pm[u, v] / (sz0 * f0_arr[v] + sz1 * f1_arr[v] + szc)
                                    sc_u = 0.0
                                    s0_u = 0.0
                                    s1_u = 0.0
                                    for v in range(u + 1, n_fl):
                                        fv = f_buf[v]
                                        sc_u += fv
                                        s0_u += fv * f0_arr[v]
                                        s1_u += fv * f1_arr[v]
                                else:
                                    s0_u = 0.0
                                    s1_u = 0.0
                                    sc_u = 0.0
                                    for v in range(u + 1, n_fl):
                                        fy0 = f0_arr[v]
                                        fy1 = f1_arr[v]
                                        z = sz0 * fy0 + sz1 * fy1 + szc
                                        f = Pm[u, v] / z if z > 0.0 else 0.0
                                        s0_u += f * fy0
                                        s1_u += f * fy1
                                        sc_u += f
                                o0 += 2.0 * (A00 * s0_u + B00 * sc_u)
                                o3 += 2.0 * (A11 * s1_u + B11 * sc_u)
                                d_het = (A01 * s1_u + B01 * sc_u) + (A10 * s0_u + B10 * sc_u)
                                o1 += d_het
                                o2 += d_het
                            else:
                                if z_min_u > 1e-300:
                                    for v in range(n_fl):
                                        f_buf[v] = Pm[u, v] / (sz0 * f0_arr[v] + sz1 * f1_arr[v] + szc)
                                    sc0 = 0.0
                                    sc1 = 0.0
                                    s0a = 0.0
                                    s0b = 0.0
                                    s1a = 0.0
                                    s1b = 0.0
                                    v = 0
                                    lim2 = n_fl - 1
                                    while v < lim2:
                                        fa = f_buf[v]
                                        fb = f_buf[v + 1]
                                        sc0 += fa
                                        sc1 += fb
                                        s0a += fa * f0_arr[v]
                                        s0b += fb * f0_arr[v + 1]
                                        s1a += fa * f1_arr[v]
                                        s1b += fb * f1_arr[v + 1]
                                        v += 2
                                    if v < n_fl:
                                        fa = f_buf[v]
                                        sc0 += fa
                                        s0a += fa * f0_arr[v]
                                        s1a += fa * f1_arr[v]
                                    sc_u = sc0 + sc1
                                    s0_u = s0a + s0b
                                    s1_u = s1a + s1b
                                else:
                                    s0_u = 0.0
                                    s1_u = 0.0
                                    sc_u = 0.0
                                    for v in range(n_fl):
                                        fy0 = f0_arr[v]
                                        fy1 = f1_arr[v]
                                        z = sz0 * fy0 + sz1 * fy1 + szc
                                        f = Pm[u, v] / z if z > 0.0 else 0.0
                                        s0_u += f * fy0
                                        s1_u += f * fy1
                                        sc_u += f
                                o0 += A00 * s0_u + B00 * sc_u
                                o1 += A01 * s1_u + B01 * sc_u
                                o2 += A10 * s0_u + B10 * sc_u
                                o3 += A11 * s1_u + B11 * sc_u
                    out[0, i] += o0
                    out[1, i] += o1
                    out[2, i] += o2
                    out[3, i] += o3
            for h in range(4):
                if mass[h] != 0.0:
                    _flip_pair(
                        float(h // 2), float(h % 2), e, a, a2, q0, q1, q2, g0, g1, g2, mass[h], out, i, t0, t1, t2, has_misread
                    )
    return out


@kernel(overloads=_OVERLOADS["_site_calls_kernel"], cache=True, nogil=True)
def _site_calls_kernel(genotype, ordered, tau_g, tau_p, calls, undetermined, scores, has_scores):
    """Release one window's calls in one pass, preferring the first genotype on a tie."""
    for i in range(len(calls)):
        g, maximum_genotype = 0, genotype[0, i]
        p_het = genotype[1, i] + genotype[2, i]
        if p_het > maximum_genotype:
            g, maximum_genotype = 1, p_het
        if genotype[3, i] > maximum_genotype:
            g, maximum_genotype = 2, genotype[3, i]
        p01, p10 = ordered[1, i], ordered[2, i]
        maximum_phase = max(p01, p10)
        called = maximum_genotype >= tau_g
        undetermined[i] = called and g == 1 and not maximum_phase >= tau_p
        if called:
            if g == 1:
                one_first = int(p10 > p01)
                calls[i, 0] = one_first
                calls[i, 1] = 1 - one_first
            else:
                calls[i, 0] = calls[i, 1] = g // 2
        if has_scores:
            scores[0, i] = maximum_genotype
            scores[1, i] = maximum_phase


def site_calls(genotype, ordered, tau_g, tau_p, calls, undetermined, scores):
    """Release one window's calls in one pass, preferring the first genotype on a tie."""
    has_scores = np.bool_(scores is not None)
    scores_arr = _EMPTY_F32_2 if scores is None else scores
    _site_calls_kernel(genotype, ordered, tau_g, tau_p, calls, undetermined, scores_arr, has_scores)


@kernel(overloads=_OVERLOADS["label_pairs"], cache=True, nogil=True)
def label_pairs(post, labels0, labels1, S):
    """float64 [B, S, S]: the ordered label-pair posteriors from the block-state posteriors post [B, n0, n1], each
    slot state's label per bin in labels0 [B, n0] and labels1 [B, n1]; states are added in their order."""
    B, n0, n1 = post.shape
    out = np.zeros((B, S, S))
    for b in range(B):
        for s0 in range(n0):
            for s1 in range(n1):
                out[b, labels0[b, s0], labels1[b, s1]] += post[b, s0, s1]
    return out


@kernel(overloads=_OVERLOADS["_median_inplace"], cache=True, inline="always", nogil=True)
def _median_inplace(arr, n):
    """Exact O(n log n) worst-case in-place median of ``arr[:n]`` (``n >= 1``) via partial heapsort."""
    if n == 1:
        return arr[0]
    if n == 2:
        return 0.5 * (arr[0] + arr[1])
    for i in range(n):
        if math.isnan(arr[i]):
            return np.nan
    for start in range(n // 2 - 1, -1, -1):
        root = start
        val = arr[root]
        while True:
            child = 2 * root + 1
            if child >= n:
                break
            if child + 1 < n and arr[child] < arr[child + 1]:
                child += 1
            if val < arr[child]:
                arr[root] = arr[child]
                root = child
            else:
                break
        arr[root] = val
    stop = (n - 1) // 2
    for end in range(n - 1, stop - 1, -1):
        val = arr[end]
        arr[end] = arr[0]
        root = 0
        while True:
            child = 2 * root + 1
            if child >= end:
                break
            if child + 1 < end and arr[child] < arr[child + 1]:
                child += 1
            if val < arr[child]:
                arr[root] = arr[child]
                root = child
            else:
                break
        arr[root] = val
    mid = n // 2
    if n % 2 == 1:
        return arr[mid]
    return 0.5 * (arr[mid - 1] + arr[mid])


@kernel(overloads=_OVERLOADS["_dnf_partition_weighted"], cache=True, inline="always", nogil=True)
def _dnf_partition_weighted(vals, wts, lo, hi):
    """3-way Dutch-National-Flag partition of ``[lo, hi)`` around median-of-3 pivot, returning ``(lt, gt, w_lt, w_eq)``."""
    mid = lo + ((hi - lo) >> 1)
    v0 = vals[lo]
    v1 = vals[mid]
    v2 = vals[hi - 1]
    if v0 < v1:
        if v1 < v2:
            piv = v1
        elif v0 < v2:
            piv = v2
        else:
            piv = v0
    else:
        if v0 < v2:
            piv = v0
        elif v1 < v2:
            piv = v2
        else:
            piv = v1
    lt = lo
    cur = lo
    gt = hi
    w_lt = 0.0
    w_eq = 0.0
    while cur < gt:
        vc = vals[cur]
        wc = wts[cur]
        if vc < piv:
            vals[cur] = vals[lt]
            vals[lt] = vc
            wts[cur] = wts[lt]
            wts[lt] = wc
            w_lt += wc
            lt += 1
            cur += 1
        elif vc > piv:
            gt -= 1
            vals[cur] = vals[gt]
            vals[gt] = vc
            wts[cur] = wts[gt]
            wts[gt] = wc
        else:
            w_eq += wc
            cur += 1
    return lt, gt, w_lt, w_eq


@kernel(overloads=_OVERLOADS["_weighted_median_inplace"], cache=True, inline="always", nogil=True)
def _weighted_median_inplace(vals, wts, n):
    """O(n) expected / O(n log n) worst-case C^1-smooth symmetric cumulative-weight quantile median (D10-19).

    Integrates the exact empirical quantile function ``Q(c)`` against the symmetric C^1 cubic smoothstep CDF
    ``S(u) = 3u^2 - 2u^3`` over ``c in [W/2 - eta, W/2 + eta]`` with ``eta = min(_QUANTILE_HALF_BAND, W/2)``
    (merging equal values' weights before accumulating). Uses 3-way Dutch-National-Flag weighted quickselect
    (with depth-bounded heapsort fallback) to isolate only the quantile band before sorting.
    """
    if n <= 0:
        return np.nan
    total_w = 0.0
    lo = 0.0
    hi = 0.0
    m = 0
    for i in range(n):
        v = vals[i]
        w = wts[i]
        if math.isnan(v) or math.isnan(w):
            return np.nan
        if w > 0.0:
            if m == 0:
                lo = v
                hi = v
            else:
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            vals[m] = v
            wts[m] = w
            m += 1
            total_w += w
    if m == 0 or total_w <= 0.0:
        return np.nan
    if hi - lo <= 1e-15:
        med = 0.5 * (lo + hi)
        return total_w * med + (1.0 - total_w) * 1.0 if total_w < 1.0 else med

    half = 0.5 * total_w
    eta = _QUANTILE_HALF_BAND if _QUANTILE_HALF_BAND < half else half
    left = half - eta
    right = half + eta
    eps_w = 1e-12 * total_w
    a = 0
    b = m
    w_before = 0.0

    # Single-pass 256-bin histogram filter reduces O(m) swaps to one linear scan + tiny band sort.
    if m > 64:
        span_v = hi - lo
        if span_v > 0.0 and math.isfinite(span_v):
            hist = np.zeros(256, dtype=np.float64)
            scale = 255.0 / span_v
            for i in range(m):
                bi = int((vals[i] - lo) * scale)
                if bi < 0:
                    bi = 0
                elif bi > 255:
                    bi = 255
                hist[bi] += wts[i]
            cum_h = 0.0
            b_lo = 0
            while b_lo < 255 and cum_h + hist[b_lo] <= left - eps_w:
                cum_h += hist[b_lo]
                b_lo += 1
            b_hi = b_lo
            cum_r = cum_h + hist[b_lo]
            while b_hi < 255 and cum_r < right + eps_w:
                b_hi += 1
                cum_r += hist[b_hi]
            # Filter strictly inside [b_lo, b_hi] in-place, accumulating exact w_before for bi < b_lo.
            w_pre = 0.0
            kept = 0
            for i in range(m):
                v = vals[i]
                w = wts[i]
                bi = int((v - lo) * scale)
                if bi < 0:
                    bi = 0
                elif bi > 255:
                    bi = 255
                if bi < b_lo:
                    w_pre += w
                elif bi <= b_hi:
                    vals[kept] = v
                    wts[kept] = w
                    kept += 1
            w_before = w_pre
            b = kept

    if b - a > 24:
        max_depth = 2 * int(math.log2(float(b - a))) + 6
        depth = 0
        while b - a > 24 and depth < max_depth:
            depth += 1
            lt, gt, w_lt, w_eq = _dnf_partition_weighted(vals, wts, a, b)
            if w_before + w_lt >= right + eps_w:
                b = lt
            elif w_before + w_lt + w_eq <= left - eps_w:
                w_before += w_lt + w_eq
                a = gt
            else:
                w_upto_gt = w_before + w_lt + w_eq
                # Trim left side [a, lt) up to left - eps_w
                if w_before + w_lt <= left - eps_w:
                    w_before += w_lt
                    a = lt
                else:
                    la = a
                    lb = lt
                    ldepth = 0
                    while lb - la > 16 and ldepth < max_depth:
                        ldepth += 1
                        lt2, gt2, w_lt2, w_eq2 = _dnf_partition_weighted(vals, wts, la, lb)
                        if w_before + w_lt2 + w_eq2 <= left - eps_w:
                            w_before += w_lt2 + w_eq2
                            la = gt2
                        elif w_before + w_lt2 <= left - eps_w:
                            w_before += w_lt2
                            la = lt2
                            break
                        else:
                            lb = lt2
                    a = la
                # Trim right side [gt, b) down to right + eps_w
                if w_upto_gt >= right + eps_w:
                    b = gt
                else:
                    ra = gt
                    rb = b
                    w_cur = w_upto_gt
                    rdepth = 0
                    while rb - ra > 16 and rdepth < max_depth:
                        rdepth += 1
                        lt2, gt2, w_lt2, w_eq2 = _dnf_partition_weighted(vals, wts, ra, rb)
                        if w_cur + w_lt2 >= right + eps_w:
                            rb = lt2
                        elif w_cur + w_lt2 + w_eq2 >= right + eps_w:
                            rb = gt2
                            break
                        else:
                            w_cur += w_lt2 + w_eq2
                            ra = gt2
                    b = rb
                break

    seg_n = b - a
    if seg_n <= 24:
        for i in range(a + 1, b):
            v_val = vals[i]
            w_val = wts[i]
            j = i - 1
            while j >= a and vals[j] > v_val:
                vals[j + 1] = vals[j]
                wts[j + 1] = wts[j]
                j -= 1
            vals[j + 1] = v_val
            wts[j + 1] = w_val
    else:
        # Depth-guard fallback: strict O(seg_n log seg_n) in-place heapsort on [a, b).
        for start in range(seg_n // 2 - 1, -1, -1):
            root = start
            v_val = vals[a + root]
            w_val = wts[a + root]
            while True:
                child = 2 * root + 1
                if child >= seg_n:
                    break
                if child + 1 < seg_n and vals[a + child] < vals[a + child + 1]:
                    child += 1
                if v_val < vals[a + child]:
                    vals[a + root] = vals[a + child]
                    wts[a + root] = wts[a + child]
                    root = child
                else:
                    break
            vals[a + root] = v_val
            wts[a + root] = w_val
        for end in range(seg_n - 1, 0, -1):
            v_val = vals[a + end]
            w_val = wts[a + end]
            vals[a + end] = vals[a]
            wts[a + end] = wts[a]
            root = 0
            while True:
                child = 2 * root + 1
                if child >= end:
                    break
                if child + 1 < end and vals[a + child] < vals[a + child + 1]:
                    child += 1
                if v_val < vals[a + child]:
                    vals[a + root] = vals[a + child]
                    wts[a + root] = wts[a + child]
                    root = child
                else:
                    break
            vals[a + root] = v_val
            wts[a + root] = w_val

    inv_span = 1.0 / (2.0 * eta)
    cum = w_before
    prev_s = 0.0
    med = 0.0
    k = a
    while k < b:
        v = vals[k]
        w_grp = wts[k]
        k += 1
        while k < b and vals[k] == v:
            w_grp += wts[k]
            k += 1
        cum += w_grp
        u = (cum - left) * inv_span
        if u <= 0.0:
            cur_s = 0.0
        elif u >= 1.0:
            cur_s = 1.0
        else:
            cur_s = u * u * (3.0 - 2.0 * u)
        dw = cur_s - prev_s
        if dw > 0.0:
            med += dw * v
            prev_s = cur_s
        if prev_s >= 1.0:
            break
    if prev_s > 0.0 and prev_s < 1.0:
        med /= prev_s
    return total_w * med + (1.0 - total_w) * 1.0 if total_w < 1.0 else med


@kernel(overloads=_OVERLOADS["orientation"], cache=True, nogil=True)
def orientation(ordered, site_bin, tau_g, B):
    """float64 [B]: per bin, C^1-smooth cumulative-weight quantile median orientation certainty (D10-19).

    Sites with ``het = P01 + P10`` ramp C^1-smoothly from weight 0 at ``tau_lo = max(0.5, 1 - 10 * (1 - tau_g))``
    to weight 1 at ``tau_g``, eliminating hard site-inclusion steps while preserving exact ordinary-median parity
    when all witness sites satisfy ``het >= tau_g``, strict permutation/chromosome-mirror invariance, and returning
    ``NaN`` where no site exceeds ``tau_lo``.
    """
    out = np.full(B, np.nan)
    n_sites = len(site_bin)
    certainty = np.empty(n_sites, dtype=np.float64)
    weights = np.empty(n_sites, dtype=np.float64)
    tau_lo = 1.0 - 10.0 * (1.0 - tau_g)
    if tau_lo < 0.5:
        tau_lo = 0.5
    inv_span = 1.0 / (tau_g - tau_lo) if tau_g > tau_lo else 0.0
    used = 0
    last = -1
    for i in range(n_sites):
        het = ordered[1, i] + ordered[2, i]
        if het > tau_lo:
            if het >= tau_g or inv_span == 0.0:
                w = 1.0
            else:
                u = (het - tau_lo) * inv_span
                w = u * u * (3.0 - 2.0 * u)
            b = site_bin[i]
            if b != last and used:
                out[last] = _weighted_median_inplace(certainty, weights, used)
                used = 0
            last = b
            certainty[used] = max(ordered[1, i], ordered[2, i]) / het
            weights[used] = w
            used += 1
    if used:
        out[last] = _weighted_median_inplace(certainty, weights, used)
    return out


__all__ = [
    "backward_to",
    "block_tables",
    "chain_messages",
    "forward_backward",
    "forward_from",
    "label_pairs",
    "orientation",
    "posterior_bins",
    "restricted",
    "site_posteriors",
    "site_calls",
]
