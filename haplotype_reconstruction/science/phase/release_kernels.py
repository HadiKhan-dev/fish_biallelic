"""Exact conditional block and site posteriors for final-state release (FP15/FP16)."""

import math

import numpy as np
from numba import types

from ...core.kernels import kernel
from ..shared.observation import misread_unordered
from ...core.numerics import log_add
from .kernels import gauge_children_terms, slot_init, slot_label, subtree_terms
from .parameters import IMPOSSIBLE_LOG_WEIGHT, POSTERIOR_LOG_FLOOR

NEG = IMPOSSIBLE_LOG_WEIGHT
_NEG_GUARD = NEG * 0.5
_LINEAR_LOG_FLOOR = -250.0  # exp(-250) * exp(-250) = exp(-500) ≈ 7.1e-218 >> float64 subnormal 2.2e-308

_F1 = types.Array(types.float64, 1, "C", False, aligned=True)
_F2 = types.Array(types.float64, 2, "C", False, aligned=True)
_F3 = types.Array(types.float64, 3, "C", False, aligned=True)
_F4 = types.Array(types.float64, 4, "C", False, aligned=True)
_I64_1 = types.Array(types.int64, 1, "C", False, aligned=True)
_I64_2 = types.Array(types.int64, 2, "C", False, aligned=True)
_I64_3 = types.Array(types.int64, 3, "C", False, aligned=True)
_I8_1 = types.Array(types.int8, 1, "C", False, aligned=True)
_I8_2_C = types.Array(types.int8, 2, "C", False, aligned=True)
_I8_2_F = types.Array(types.int8, 2, "F", False, aligned=True)
_I8_3 = types.Array(types.int8, 3, "C", False, aligned=True)
_F32_2 = types.Array(types.float32, 2, "C", False, aligned=True)
_B2 = types.Array(types.boolean, 2, "C", False, aligned=True)

_OVERLOADS = {
    "_lse": ((types.float64, types.float64),),
    "_pack_slot_transitions": (
        (types.int64, types.int64, types.int64, _F2, _F2, _F1, _F1, _F1, _F1, _F1, _F1),
    ),
    "block_tables": (
        (
            types.int64,
            _I64_1,
            _I64_1,
            _F4,
            _I64_3,
            _I8_3,
            _I64_2,
            _I64_1,
            _I64_1,
            _I8_1,
            types.int64,
            _F2,
            _F2,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
            types.float64,
            types.float64,
            _F1,
        ),
    ),
    "_extract_linear_slot": ((_F2, types.int64, _F1, _F1, _F1),),
    "_step_lin_fwd_2d": (
        (
            _F2,
            _F2,
            _F2,
            _F1,
            _F1,
            types.int64,
            types.int64,
            types.int64,
            types.float64,
            types.float64,
            types.float64,
            _F1,
            _F1,
            _F1,
            types.float64,
            types.float64,
            types.float64,
            _F1,
            _F1,
            _F1,
        ),
    ),
    "_step_lin_bwd_2d": (
        (
            _F2,
            _F2,
            _F2,
            _F1,
            _F1,
            types.int64,
            types.int64,
            types.int64,
            types.float64,
            types.float64,
            types.float64,
            _F1,
            _F1,
            _F1,
            types.float64,
            types.float64,
            types.float64,
            _F1,
            _F1,
            _F1,
        ),
    ),
    "_step_log_fwd_2d": ((_F2, _F2, _F2, _F1, _F2, _F2, types.int64, types.int64, types.int64, types.int64),),
    "_step_log_bwd_2d": ((_F2, _F2, _F2, _F1, _F1, _F2, _F2, types.int64, types.int64, types.int64, types.int64),),
    "_step_fwd_into": (
        (
            _F3,
            _F2,
            _F2,
            _F2,
            types.int64,
            types.int64,
            _F3,
            _F3,
            _F2,
            _F2,
            _F2,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
        ),
    ),
    "_step_bwd_into": (
        (
            _F3,
            _F2,
            _F2,
            _F2,
            types.int64,
            types.int64,
            _F3,
            _F2,
            _F2,
            _F2,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
            _F1,
        ),
    ),
    "forward_backward": ((_F4, _F2, _F2, _F3, types.int64, _B2),),
    "chain_messages": ((_F4, _F2, _F2, _F3),),
    "posterior_bins": ((_F4, _F4),),
    "restricted": ((_F3, _B2),),
    "forward_from": ((_F3, _F4, _F2, _F2, _F3, types.int64, types.int64),),
    "backward_to": ((_F3, _F4, _F2, _F2, _F3, types.int64, types.int64, _B2),),
    "_flip_pair": (
        (
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            types.float32,
            types.float32,
            types.float32,
            types.float64,
            _F2,
            types.int64,
            types.UniTuple(types.float64, 3),
            types.float64,
        ),
    ),
    "site_posteriors": (
        (_F3, _I64_1, _I8_2_C, _F32_2, _F2, types.float64, _F2, _I64_2, _F2, types.float64),
        (_F3, _I64_1, _I8_2_F, _F32_2, _F2, types.float64, _F2, _I64_2, _F2, types.float64),
    ),
    "site_calls": tuple(
        (
            types.Array(types.float64, 2, "C"),
            types.Array(types.float64, 2, "C"),
            types.float64,
            types.float64,
            types.Array(types.int8, 2, "C"),
            types.Array(types.boolean, 1, "C"),
            score_type,
        )
        for score_type in (types.none, types.Array(types.float32, 2, "C"), types.Array(types.float32, 2, "A"))
    ),
    "label_pairs": ((_F3, _I64_2, _I64_2, types.int64),),
    "orientation": ((_F2, _I64_1, types.float64, types.int64),),
}


@kernel(overloads=_OVERLOADS["_lse"], cache=True, nogil=True)
def _lse(a, b):
    if a < b:
        a, b = b, a
    if b <= NEG:
        return a
    return log_add(a, b)


@kernel(overloads=_OVERLOADS["_pack_slot_transitions"], cache=True, nogil=True)
def _pack_slot_transitions(kind, B, S, lstay, lmove, mstay, mmove, ain, astay, bout, ldest):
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
            exp_bout = math.exp(bout[eb])
            l_bstay = math.log(1.0 - exp_bout) if exp_bout < 1.0 else NEG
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


@kernel(overloads=_OVERLOADS["block_tables"], cache=True, nogil=True)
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
        for s0 in range(n0):
            labs0[b, s0] = slot_label(kinds[0], parents[0], s0, X, b)
        for s1 in range(n1):
            labs1[b, s1] = slot_label(kinds[1], parents[1], s1, X, b)
        for g in range(G):
            hp = subtree_terms(n, b, g, E, X, V, par, desc, mark, F0, F1, Pm)
            for s0 in range(n0):
                l0 = labs0[b, s0]
                for s1 in range(n1):
                    l1 = labs1[b, s1]
                    e = E[n, l0, l1, b] + F0[l0] + F1[l1]
                    if hp:
                        e += Pm[l0, l1]
                    if b == 0:
                        e += slot_init(kinds[0], s0, init_copy, init_bottom, ldest) + slot_init(
                            kinds[1], s1, init_copy, init_bottom, ldest
                        )
                    em[b, s0, s1, g] = e
        if b > 0 and G == 2:
            for h in range(2):
                for g in range(2):
                    TG[b, h, g] = gauge_children_terms(b, h, g, V, child_tracks, mstay, mmove)
    T0 = _pack_slot_transitions(kinds[0], B, S, lstay, lmove, mstay, mmove, ain, astay, bout, ldest)
    T1 = _pack_slot_transitions(kinds[1], B, S, lstay, lmove, mstay, mmove, ain, astay, bout, ldest)
    return em, T0, T1, TG, labs0, labs1


@kernel(overloads=_OVERLOADS["_extract_linear_slot"], cache=True, nogil=True)
def _extract_linear_slot(T, b, p_diag, p_move, p_enter):
    """Extract non-negative diagonal + rank-1/rank-2 linear transition weights for bin b."""
    kind = int(T[0, 0])
    S = int(T[0, 1])
    if kind == 0:
        for l in range(S):
            ls = T[b, 8 + l]
            lm = T[b, 8 + S + l]
            p_move[l] = math.exp(lm)
            p_diag[l] = -math.expm1(lm - ls) * math.exp(ls)
        return 0.0, 0.0, 0.0
    p_cstay = math.exp(T[b, 1])
    p_cswap = math.exp(T[b, 2])
    p_ain = math.exp(T[b, 3])
    p_exit = math.exp(T[b, 4])
    p_bstay = math.exp(T[b, 5])
    for l in range(S):
        ls = T[b, 8 + l]
        lm = T[b, 8 + S + l]
        p_move[l] = p_bstay * math.exp(lm)
        p_diag[l] = p_bstay * (-math.expm1(lm - ls) * math.exp(ls))
        p_enter[l] = p_ain * T[0, 8 + S + l]
    return p_cstay, p_cswap, p_exit


@kernel(overloads=_OVERLOADS["_step_lin_fwd_2d"], cache=True, nogil=True)
def _step_lin_fwd_2d(
    src,
    tmp,
    dst,
    col_a,
    col_b,
    kind0,
    kind1,
    S,
    p_cstay0,
    p_cswap0,
    p_exit0,
    p_diag0,
    p_move0,
    p_enter0,
    p_cstay1,
    p_cswap1,
    p_exit1,
    p_diag1,
    p_move1,
    p_enter1,
):
    """Zero-allocation O(n0 * n1) linear-space forward transition (100% unit-stride inner loops)."""
    n0, n1 = src.shape
    # Pass 1: Axis 0 (r0 -> s0), unit-stride along r1
    if kind0 == 0:
        for r1 in range(n1):
            col_a[r1] = 0.0
        for r0 in range(n0):
            for r1 in range(n1):
                col_a[r1] += src[r0, r1]
        for s0 in range(n0):
            pd = p_diag0[s0]
            pm = p_move0[s0]
            for r1 in range(n1):
                tmp[s0, r1] = pd * src[s0, r1] + pm * col_a[r1]
    else:
        for r1 in range(n1):
            col_a[r1] = 0.0
        for r0 in range(2, n0):
            for r1 in range(n1):
                col_a[r1] += src[r0, r1]
        for r1 in range(n1):
            v0 = src[0, r1]
            v1 = src[1, r1]
            vf = col_a[r1]
            tmp[0, r1] = p_cstay0 * v0 + p_cswap0 * v1 + p_exit0 * vf
            tmp[1, r1] = p_cswap0 * v0 + p_cstay0 * v1 + p_exit0 * vf
            col_b[r1] = v0 + v1
        for l in range(S):
            s0 = 2 + l
            pd = p_diag0[l]
            pm = p_move0[l]
            pe = p_enter0[l]
            for r1 in range(n1):
                tmp[s0, r1] = pd * src[s0, r1] + pm * col_a[r1] + pe * col_b[r1]

    # Pass 2: Axis 1 (r1 -> s1), unit-stride along s1
    if kind1 == 0:
        for s0 in range(n0):
            tot = 0.0
            for r1 in range(n1):
                tot += tmp[s0, r1]
            for s1 in range(n1):
                dst[s0, s1] = p_diag1[s1] * tmp[s0, s1] + p_move1[s1] * tot
    else:
        for s0 in range(n0):
            v0 = tmp[s0, 0]
            v1 = tmp[s0, 1]
            vf = 0.0
            for r1 in range(2, n1):
                vf += tmp[s0, r1]
            vc = v0 + v1
            dst[s0, 0] = p_cstay1 * v0 + p_cswap1 * v1 + p_exit1 * vf
            dst[s0, 1] = p_cswap1 * v0 + p_cstay1 * v1 + p_exit1 * vf
            for l in range(S):
                dst[s0, 2 + l] = p_diag1[l] * tmp[s0, 2 + l] + p_move1[l] * vf + p_enter1[l] * vc


@kernel(overloads=_OVERLOADS["_step_lin_bwd_2d"], cache=True, nogil=True)
def _step_lin_bwd_2d(
    src,
    tmp,
    dst,
    col_a,
    col_b,
    kind0,
    kind1,
    S,
    p_cstay0,
    p_cswap0,
    p_exit0,
    p_diag0,
    p_move0,
    p_enter0,
    p_cstay1,
    p_cswap1,
    p_exit1,
    p_diag1,
    p_move1,
    p_enter1,
):
    """Zero-allocation O(n0 * n1) linear-space backward (adjoint) transition (100% unit-stride inner loops)."""
    n0, n1 = src.shape
    # Pass 1: Axis 1 adjoint (s1 -> r1)
    if kind1 == 0:
        for s0 in range(n0):
            wm = 0.0
            for s1 in range(n1):
                wm += p_move1[s1] * src[s0, s1]
            for r1 in range(n1):
                tmp[s0, r1] = p_diag1[r1] * src[s0, r1] + wm
    else:
        for s0 in range(n0):
            w0 = src[s0, 0]
            w1 = src[s0, 1]
            wm = 0.0
            we = 0.0
            for l in range(S):
                wl = src[s0, 2 + l]
                wm += p_move1[l] * wl
                we += p_enter1[l] * wl
            tmp[s0, 0] = p_cstay1 * w0 + p_cswap1 * w1 + we
            tmp[s0, 1] = p_cswap1 * w0 + p_cstay1 * w1 + we
            mv = p_exit1 * (w0 + w1) + wm
            for l in range(S):
                tmp[s0, 2 + l] = p_diag1[l] * src[s0, 2 + l] + mv

    # Pass 2: Axis 0 adjoint (s0 -> r0), unit-stride along r1
    if kind0 == 0:
        for r1 in range(n1):
            col_a[r1] = 0.0
        for s0 in range(n0):
            pm = p_move0[s0]
            for r1 in range(n1):
                col_a[r1] += pm * tmp[s0, r1]
        for r0 in range(n0):
            pd = p_diag0[r0]
            for r1 in range(n1):
                dst[r0, r1] = pd * tmp[r0, r1] + col_a[r1]
    else:
        for r1 in range(n1):
            col_a[r1] = 0.0
            col_b[r1] = 0.0
        for l in range(S):
            s0 = 2 + l
            pm = p_move0[l]
            pe = p_enter0[l]
            for r1 in range(n1):
                v = tmp[s0, r1]
                col_a[r1] += pm * v
                col_b[r1] += pe * v
        for r1 in range(n1):
            w0 = tmp[0, r1]
            w1 = tmp[1, r1]
            dst[0, r1] = p_cstay0 * w0 + p_cswap0 * w1 + col_b[r1]
            dst[1, r1] = p_cswap0 * w0 + p_cstay0 * w1 + col_b[r1]
            col_a[r1] += p_exit0 * (w0 + w1)
        for l in range(S):
            r0 = 2 + l
            pd = p_diag0[l]
            for r1 in range(n1):
                dst[r0, r1] = pd * tmp[r0, r1] + col_a[r1]


@kernel(overloads=_OVERLOADS["_step_log_fwd_2d"], cache=True, nogil=True)
def _step_log_fwd_2d(src, tmp, dst, pref, T0, T1, b, kind0, kind1, S):
    """Exact O(n0 * n1) prefix/suffix log-space forward transition (zero underflow or cancellation)."""
    n0, n1 = src.shape
    # Pass 1: Axis 0 (r0 -> s0) for each r1
    if kind0 == 0:
        for r1 in range(n1):
            pref[0] = NEG
            for r0 in range(S - 1):
                pref[r0 + 1] = _lse(pref[r0], src[r0, r1])
            suff = NEG
            for s0 in range(S - 1, -1, -1):
                other = _lse(pref[s0], suff)
                sv = src[s0, r1]
                ls = T0[b, 8 + s0]
                lm = T0[b, 8 + S + s0]
                stay_v = sv + ls if (sv > _NEG_GUARD and ls > _NEG_GUARD) else NEG
                move_v = other + lm if (other > _NEG_GUARD and lm > _NEG_GUARD) else NEG
                tmp[s0, r1] = _lse(stay_v, move_v)
                suff = _lse(suff, sv)
    else:
        c_stay = T0[b, 1]
        c_swap = T0[b, 2]
        l_ain = T0[b, 3]
        l_exit = T0[b, 4]
        l_bstay = T0[b, 5]
        for r1 in range(n1):
            a0 = src[0, r1]
            a1 = src[1, r1]
            l_c = _lse(a0, a1)
            pref[0] = NEG
            for k in range(S - 1):
                pref[k + 1] = _lse(pref[k], src[2 + k, r1])
            l_f = _lse(pref[S - 1], src[2 + S - 1, r1])
            from_f = l_f + l_exit if (l_f > _NEG_GUARD and l_exit > _NEG_GUARD) else NEG
            t00 = a0 + c_stay if (a0 > _NEG_GUARD and c_stay > _NEG_GUARD) else NEG
            t10 = a1 + c_swap if (a1 > _NEG_GUARD and c_swap > _NEG_GUARD) else NEG
            tmp[0, r1] = _lse(_lse(t00, t10), from_f)
            t01 = a0 + c_swap if (a0 > _NEG_GUARD and c_swap > _NEG_GUARD) else NEG
            t11 = a1 + c_stay if (a1 > _NEG_GUARD and c_stay > _NEG_GUARD) else NEG
            tmp[1, r1] = _lse(_lse(t01, t11), from_f)
            from_c = l_c + l_ain if (l_c > _NEG_GUARD and l_ain > _NEG_GUARD) else NEG
            suff = NEG
            for l in range(S - 1, -1, -1):
                s0 = 2 + l
                sv = src[s0, r1]
                other = _lse(pref[l], suff)
                ls = T0[b, 8 + l]
                lm = T0[b, 8 + S + l]
                ld = T0[0, 8 + l]
                stay_v = sv + (l_bstay + ls) if (sv > _NEG_GUARD and l_bstay > _NEG_GUARD and ls > _NEG_GUARD) else NEG
                move_v = (
                    other + (l_bstay + lm) if (other > _NEG_GUARD and l_bstay > _NEG_GUARD and lm > _NEG_GUARD) else NEG
                )
                ent_v = from_c + ld if (from_c > _NEG_GUARD and ld > _NEG_GUARD) else NEG
                tmp[s0, r1] = _lse(_lse(stay_v, move_v), ent_v)
                suff = _lse(suff, sv)

    # Pass 2: Axis 1 (r1 -> s1) for each s0
    if kind1 == 0:
        for s0 in range(n0):
            pref[0] = NEG
            for r1 in range(S - 1):
                pref[r1 + 1] = _lse(pref[r1], tmp[s0, r1])
            suff = NEG
            for s1 in range(S - 1, -1, -1):
                other = _lse(pref[s1], suff)
                sv = tmp[s0, s1]
                ls = T1[b, 8 + s1]
                lm = T1[b, 8 + S + s1]
                stay_v = sv + ls if (sv > _NEG_GUARD and ls > _NEG_GUARD) else NEG
                move_v = other + lm if (other > _NEG_GUARD and lm > _NEG_GUARD) else NEG
                dst[s0, s1] = _lse(stay_v, move_v)
                suff = _lse(suff, sv)
    else:
        c_stay = T1[b, 1]
        c_swap = T1[b, 2]
        l_ain = T1[b, 3]
        l_exit = T1[b, 4]
        l_bstay = T1[b, 5]
        for s0 in range(n0):
            a0 = tmp[s0, 0]
            a1 = tmp[s0, 1]
            l_c = _lse(a0, a1)
            pref[0] = NEG
            for k in range(S - 1):
                pref[k + 1] = _lse(pref[k], tmp[s0, 2 + k])
            l_f = _lse(pref[S - 1], tmp[s0, 2 + S - 1])
            from_f = l_f + l_exit if (l_f > _NEG_GUARD and l_exit > _NEG_GUARD) else NEG
            t00 = a0 + c_stay if (a0 > _NEG_GUARD and c_stay > _NEG_GUARD) else NEG
            t10 = a1 + c_swap if (a1 > _NEG_GUARD and c_swap > _NEG_GUARD) else NEG
            dst[s0, 0] = _lse(_lse(t00, t10), from_f)
            t01 = a0 + c_swap if (a0 > _NEG_GUARD and c_swap > _NEG_GUARD) else NEG
            t11 = a1 + c_stay if (a1 > _NEG_GUARD and c_stay > _NEG_GUARD) else NEG
            dst[s0, 1] = _lse(_lse(t01, t11), from_f)
            from_c = l_c + l_ain if (l_c > _NEG_GUARD and l_ain > _NEG_GUARD) else NEG
            suff = NEG
            for l in range(S - 1, -1, -1):
                s1 = 2 + l
                sv = tmp[s0, s1]
                other = _lse(pref[l], suff)
                ls = T1[b, 8 + l]
                lm = T1[b, 8 + S + l]
                ld = T1[0, 8 + l]
                stay_v = sv + (l_bstay + ls) if (sv > _NEG_GUARD and l_bstay > _NEG_GUARD and ls > _NEG_GUARD) else NEG
                move_v = (
                    other + (l_bstay + lm) if (other > _NEG_GUARD and l_bstay > _NEG_GUARD and lm > _NEG_GUARD) else NEG
                )
                ent_v = from_c + ld if (from_c > _NEG_GUARD and ld > _NEG_GUARD) else NEG
                dst[s0, s1] = _lse(_lse(stay_v, move_v), ent_v)
                suff = _lse(suff, sv)


@kernel(overloads=_OVERLOADS["_step_log_bwd_2d"], cache=True, nogil=True)
def _step_log_bwd_2d(src, tmp, dst, pref, ubuf, T0, T1, b, kind0, kind1, S):
    """Exact O(n0 * n1) prefix/suffix log-space backward (adjoint) transition."""
    n0, n1 = src.shape
    # Pass 1: Axis 1 adjoint (s1 -> r1) for each s0
    if kind1 == 0:
        for s0 in range(n0):
            pref[0] = NEG
            for s1 in range(S):
                v = src[s0, s1]
                lm = T1[b, 8 + S + s1]
                u = lm + v if (v > _NEG_GUARD and lm > _NEG_GUARD) else NEG
                ubuf[s1] = u
                if s1 < S - 1:
                    pref[s1 + 1] = _lse(pref[s1], u)
            suff = NEG
            for r1 in range(S - 1, -1, -1):
                move_v = _lse(pref[r1], suff)
                sv = src[s0, r1]
                ls = T1[b, 8 + r1]
                stay_v = ls + sv if (sv > _NEG_GUARD and ls > _NEG_GUARD) else NEG
                tmp[s0, r1] = _lse(stay_v, move_v)
                suff = _lse(suff, ubuf[r1])
    else:
        c_stay = T1[b, 1]
        c_swap = T1[b, 2]
        l_ain = T1[b, 3]
        l_exit = T1[b, 4]
        l_bstay = T1[b, 5]
        for s0 in range(n0):
            w0 = src[s0, 0]
            w1 = src[s0, 1]
            l_c = _lse(w0, w1)
            to_f = NEG
            pref[0] = NEG
            for l in range(S):
                v = src[s0, 2 + l]
                ld = T1[0, 8 + l]
                if v > _NEG_GUARD and l_ain > _NEG_GUARD and ld > _NEG_GUARD:
                    to_f = _lse(to_f, (l_ain + ld) + v)
                lm = T1[b, 8 + S + l]
                u = (l_bstay + lm) + v if (v > _NEG_GUARD and l_bstay > _NEG_GUARD and lm > _NEG_GUARD) else NEG
                ubuf[l] = u
                if l < S - 1:
                    pref[l + 1] = _lse(pref[l], u)
            t00 = c_stay + w0 if (c_stay > _NEG_GUARD and w0 > _NEG_GUARD) else NEG
            t01 = c_swap + w1 if (c_swap > _NEG_GUARD and w1 > _NEG_GUARD) else NEG
            tmp[s0, 0] = _lse(_lse(t00, t01), to_f)
            t10 = c_swap + w0 if (c_swap > _NEG_GUARD and w0 > _NEG_GUARD) else NEG
            t11 = c_stay + w1 if (c_stay > _NEG_GUARD and w1 > _NEG_GUARD) else NEG
            tmp[s0, 1] = _lse(_lse(t10, t11), to_f)
            exit_c = l_exit + l_c if (l_exit > _NEG_GUARD and l_c > _NEG_GUARD) else NEG
            suff = NEG
            for k in range(S - 1, -1, -1):
                r1 = 2 + k
                move_v = _lse(pref[k], suff)
                sv = src[s0, r1]
                ls = T1[b, 8 + k]
                stay_v = (l_bstay + ls) + sv if (sv > _NEG_GUARD and l_bstay > _NEG_GUARD and ls > _NEG_GUARD) else NEG
                tmp[s0, r1] = _lse(_lse(stay_v, move_v), exit_c)
                suff = _lse(suff, ubuf[k])

    # Pass 2: Axis 0 adjoint (s0 -> r0) for each r1
    if kind0 == 0:
        for r1 in range(n1):
            pref[0] = NEG
            for s0 in range(S):
                v = tmp[s0, r1]
                lm = T0[b, 8 + S + s0]
                u = lm + v if (v > _NEG_GUARD and lm > _NEG_GUARD) else NEG
                ubuf[s0] = u
                if s0 < S - 1:
                    pref[s0 + 1] = _lse(pref[s0], u)
            suff = NEG
            for r0 in range(S - 1, -1, -1):
                move_v = _lse(pref[r0], suff)
                sv = tmp[r0, r1]
                ls = T0[b, 8 + r0]
                stay_v = ls + sv if (sv > _NEG_GUARD and ls > _NEG_GUARD) else NEG
                dst[r0, r1] = _lse(stay_v, move_v)
                suff = _lse(suff, ubuf[r0])
    else:
        c_stay = T0[b, 1]
        c_swap = T0[b, 2]
        l_ain = T0[b, 3]
        l_exit = T0[b, 4]
        l_bstay = T0[b, 5]
        for r1 in range(n1):
            w0 = tmp[0, r1]
            w1 = tmp[1, r1]
            l_c = _lse(w0, w1)
            to_f = NEG
            pref[0] = NEG
            for l in range(S):
                v = tmp[2 + l, r1]
                ld = T0[0, 8 + l]
                if v > _NEG_GUARD and l_ain > _NEG_GUARD and ld > _NEG_GUARD:
                    to_f = _lse(to_f, (l_ain + ld) + v)
                lm = T0[b, 8 + S + l]
                u = (l_bstay + lm) + v if (v > _NEG_GUARD and l_bstay > _NEG_GUARD and lm > _NEG_GUARD) else NEG
                ubuf[l] = u
                if l < S - 1:
                    pref[l + 1] = _lse(pref[l], u)
            t00 = c_stay + w0 if (c_stay > _NEG_GUARD and w0 > _NEG_GUARD) else NEG
            t01 = c_swap + w1 if (c_swap > _NEG_GUARD and w1 > _NEG_GUARD) else NEG
            dst[0, r1] = _lse(_lse(t00, t01), to_f)
            t10 = c_swap + w0 if (c_swap > _NEG_GUARD and w0 > _NEG_GUARD) else NEG
            t11 = c_stay + w1 if (c_stay > _NEG_GUARD and w1 > _NEG_GUARD) else NEG
            dst[1, r1] = _lse(_lse(t10, t11), to_f)
            exit_c = l_exit + l_c if (l_exit > _NEG_GUARD and l_c > _NEG_GUARD) else NEG
            suff = NEG
            for k in range(S - 1, -1, -1):
                r0 = 2 + k
                move_v = _lse(pref[k], suff)
                sv = tmp[r0, r1]
                ls = T0[b, 8 + k]
                stay_v = (l_bstay + ls) + sv if (sv > _NEG_GUARD and l_bstay > _NEG_GUARD and ls > _NEG_GUARD) else NEG
                dst[r0, r1] = _lse(_lse(stay_v, move_v), exit_c)
                suff = _lse(suff, ubuf[k])


@kernel(overloads=_OVERLOADS["_step_fwd_into"], cache=True, nogil=True)
def _step_fwd_into(
    prev,
    T0,
    T1,
    TGb,
    b,
    G,
    out,
    Bm,
    buf0,
    buf1,
    buf2,
    col_a,
    col_b,
    pref,
    p_diag0,
    p_move0,
    p_enter0,
    p_diag1,
    p_move1,
    p_enter1,
):
    """Zero-allocation forward transition: out[s0, s1, g] = logsumexp (prev + T0 + T1 + TG)."""
    n0, n1 = prev.shape[0], prev.shape[1]
    kind0 = int(T0[0, 0])
    kind1 = int(T1[0, 0])
    S = int(T0[0, 1])
    use_lin = T0[b, 0] > 0.5 and T1[b, 0] > 0.5
    p_cstay0 = p_cswap0 = p_exit0 = 0.0
    p_cstay1 = p_cswap1 = p_exit1 = 0.0
    if use_lin:
        p_cstay0, p_cswap0, p_exit0 = _extract_linear_slot(T0, b, p_diag0, p_move0, p_enter0)
        p_cstay1, p_cswap1, p_exit1 = _extract_linear_slot(T1, b, p_diag1, p_move1, p_enter1)
    if G == 1:
        m_0 = NEG
        for r0 in range(n0):
            for r1 in range(n1):
                v = prev[r0, r1, 0]
                if v > m_0:
                    m_0 = v
        if m_0 <= _NEG_GUARD:
            for s0 in range(n0):
                for s1 in range(n1):
                    out[s0, s1, 0] = NEG
            return
        if use_lin:
            for r0 in range(n0):
                for r1 in range(n1):
                    d = prev[r0, r1, 0] - m_0
                    buf0[r0, r1] = math.exp(d) if d > -745.0 else 0.0
            _step_lin_fwd_2d(
                buf0,
                buf1,
                buf2,
                col_a,
                col_b,
                kind0,
                kind1,
                S,
                p_cstay0,
                p_cswap0,
                p_exit0,
                p_diag0,
                p_move0,
                p_enter0,
                p_cstay1,
                p_cswap1,
                p_exit1,
                p_diag1,
                p_move1,
                p_enter1,
            )
            for s0 in range(n0):
                for s1 in range(n1):
                    v = buf2[s0, s1]
                    out[s0, s1, 0] = m_0 + math.log(v) if v > 0.0 else NEG
        else:
            for r0 in range(n0):
                for r1 in range(n1):
                    buf0[r0, r1] = prev[r0, r1, 0]
            _step_log_fwd_2d(buf0, buf1, buf2, pref, T0, T1, b, kind0, kind1, S)
            for s0 in range(n0):
                for s1 in range(n1):
                    out[s0, s1, 0] = buf2[s0, s1]
        return

    # G == 2
    m_0 = NEG
    m_1 = NEG
    for r0 in range(n0):
        for r1 in range(n1):
            v0 = prev[r0, r1, 0]
            if v0 > m_0:
                m_0 = v0
            v1 = prev[r0, r1, 1]
            if v1 > m_1:
                m_1 = v1
    t00 = TGb[0, 0]
    t01 = TGb[0, 1]
    t10 = TGb[1, 0]
    t11 = TGb[1, 1]
    # Fast linear path for both gauges + 2x2 gauge mix without per-cell _lse when scales are safe.
    if use_lin:
        tg_max = max(max(t00, t01), max(t10, t11))
        tg_min = min(min(t00, t01), min(t10, t11))
        both_live = m_0 > _NEG_GUARD and m_1 > _NEG_GUARD
        lin_gauge = (
            tg_max > _NEG_GUARD
            and (tg_min - tg_max) >= -200.0
            and (not both_live or abs(m_0 - m_1) <= 200.0)
        )
        if lin_gauge:
            if m_0 <= _NEG_GUARD and m_1 <= _NEG_GUARD:
                for s0 in range(n0):
                    for s1 in range(n1):
                        out[s0, s1, 0] = NEG
                        out[s0, s1, 1] = NEG
                return
            for h in range(2):
                m_h = m_0 if h == 0 else m_1
                if m_h <= _NEG_GUARD:
                    for s0 in range(n0):
                        for s1 in range(n1):
                            Bm[s0, s1, h] = 0.0
                else:
                    for r0 in range(n0):
                        for r1 in range(n1):
                            d = prev[r0, r1, h] - m_h
                            buf0[r0, r1] = math.exp(d) if d > -745.0 else 0.0
                    _step_lin_fwd_2d(
                        buf0,
                        buf1,
                        buf2,
                        col_a,
                        col_b,
                        kind0,
                        kind1,
                        S,
                        p_cstay0,
                        p_cswap0,
                        p_exit0,
                        p_diag0,
                        p_move0,
                        p_enter0,
                        p_cstay1,
                        p_cswap1,
                        p_exit1,
                        p_diag1,
                        p_move1,
                        p_enter1,
                    )
                    for s0 in range(n0):
                        for s1 in range(n1):
                            Bm[s0, s1, h] = buf2[s0, s1]
            m_base = m_0 if m_0 >= m_1 else m_1
            w00 = math.exp((m_0 - m_base) + (t00 - tg_max)) if m_0 > _NEG_GUARD else 0.0
            w01 = math.exp((m_0 - m_base) + (t01 - tg_max)) if m_0 > _NEG_GUARD else 0.0
            w10 = math.exp((m_1 - m_base) + (t10 - tg_max)) if m_1 > _NEG_GUARD else 0.0
            w11 = math.exp((m_1 - m_base) + (t11 - tg_max)) if m_1 > _NEG_GUARD else 0.0
            shift = m_base + tg_max
            for s0 in range(n0):
                for s1 in range(n1):
                    b0 = Bm[s0, s1, 0]
                    b1 = Bm[s0, s1, 1]
                    c0 = w00 * b0 + w10 * b1
                    c1 = w01 * b0 + w11 * b1
                    out[s0, s1, 0] = shift + math.log(c0) if c0 > 0.0 else NEG
                    out[s0, s1, 1] = shift + math.log(c1) if c1 > 0.0 else NEG
            return
    for h in range(2):
        m_h = m_0 if h == 0 else m_1
        if m_h <= _NEG_GUARD:
            for s0 in range(n0):
                for s1 in range(n1):
                    Bm[s0, s1, h] = NEG
            continue
        if use_lin:
            for r0 in range(n0):
                for r1 in range(n1):
                    d = prev[r0, r1, h] - m_h
                    buf0[r0, r1] = math.exp(d) if d > -745.0 else 0.0
            _step_lin_fwd_2d(
                buf0,
                buf1,
                buf2,
                col_a,
                col_b,
                kind0,
                kind1,
                S,
                p_cstay0,
                p_cswap0,
                p_exit0,
                p_diag0,
                p_move0,
                p_enter0,
                p_cstay1,
                p_cswap1,
                p_exit1,
                p_diag1,
                p_move1,
                p_enter1,
            )
            for s0 in range(n0):
                for s1 in range(n1):
                    v = buf2[s0, s1]
                    Bm[s0, s1, h] = m_h + math.log(v) if v > 0.0 else NEG
        else:
            for r0 in range(n0):
                for r1 in range(n1):
                    buf0[r0, r1] = prev[r0, r1, h]
            _step_log_fwd_2d(buf0, buf1, buf2, pref, T0, T1, b, kind0, kind1, S)
            for s0 in range(n0):
                for s1 in range(n1):
                    Bm[s0, s1, h] = buf2[s0, s1]
    for s0 in range(n0):
        for s1 in range(n1):
            b0 = Bm[s0, s1, 0]
            b1 = Bm[s0, s1, 1]
            v00 = b0 + t00 if (b0 > _NEG_GUARD and t00 > _NEG_GUARD) else NEG
            v10 = b1 + t10 if (b1 > _NEG_GUARD and t10 > _NEG_GUARD) else NEG
            out[s0, s1, 0] = _lse(v00, v10)
            v01 = b0 + t01 if (b0 > _NEG_GUARD and t01 > _NEG_GUARD) else NEG
            v11 = b1 + t11 if (b1 > _NEG_GUARD and t11 > _NEG_GUARD) else NEG
            out[s0, s1, 1] = _lse(v01, v11)


@kernel(overloads=_OVERLOADS["_step_bwd_into"], cache=True, nogil=True)
def _step_bwd_into(
    nxt,
    T0,
    T1,
    TGb,
    b,
    G,
    out,
    buf0,
    buf1,
    buf2,
    col_a,
    col_b,
    pref,
    ubuf,
    p_diag0,
    p_move0,
    p_enter0,
    p_diag1,
    p_move1,
    p_enter1,
):
    """Zero-allocation backward transition: out[r0, r1, h] = logsumexp (T0 + T1 + TG + nxt)."""
    n0, n1 = nxt.shape[0], nxt.shape[1]
    kind0 = int(T0[0, 0])
    kind1 = int(T1[0, 0])
    S = int(T0[0, 1])
    use_lin = T0[b, 0] > 0.5 and T1[b, 0] > 0.5
    p_cstay0 = p_cswap0 = p_exit0 = 0.0
    p_cstay1 = p_cswap1 = p_exit1 = 0.0
    if use_lin:
        p_cstay0, p_cswap0, p_exit0 = _extract_linear_slot(T0, b, p_diag0, p_move0, p_enter0)
        p_cstay1, p_cswap1, p_exit1 = _extract_linear_slot(T1, b, p_diag1, p_move1, p_enter1)
    if use_lin and G == 2:
        m_0 = NEG
        m_1 = NEG
        for s0 in range(n0):
            for s1 in range(n1):
                v0 = nxt[s0, s1, 0]
                if v0 > m_0:
                    m_0 = v0
                v1 = nxt[s0, s1, 1]
                if v1 > m_1:
                    m_1 = v1
        t00 = TGb[0, 0]
        t01 = TGb[0, 1]
        t10 = TGb[1, 0]
        t11 = TGb[1, 1]
        tg_max = max(max(t00, t01), max(t10, t11))
        tg_min = min(min(t00, t01), min(t10, t11))
        both_live = m_0 > _NEG_GUARD and m_1 > _NEG_GUARD
        if tg_max > _NEG_GUARD and (tg_min - tg_max) >= -200.0 and (not both_live or abs(m_0 - m_1) <= 200.0):
            if m_0 <= _NEG_GUARD and m_1 <= _NEG_GUARD:
                for r0 in range(n0):
                    for r1 in range(n1):
                        out[r0, r1, 0] = NEG
                        out[r0, r1, 1] = NEG
                return
            m_base = m_0 if m_0 >= m_1 else m_1
            w00 = math.exp((m_0 - m_base) + (t00 - tg_max)) if m_0 > _NEG_GUARD else 0.0
            w01 = math.exp((m_1 - m_base) + (t01 - tg_max)) if m_1 > _NEG_GUARD else 0.0
            w10 = math.exp((m_0 - m_base) + (t10 - tg_max)) if m_0 > _NEG_GUARD else 0.0
            w11 = math.exp((m_1 - m_base) + (t11 - tg_max)) if m_1 > _NEG_GUARD else 0.0
            shift = m_base + tg_max
            # By linearity of the adjoint transition, transform g=0 and g=1 once each then mix 2x2.
            if m_0 > _NEG_GUARD:
                for s0 in range(n0):
                    for s1 in range(n1):
                        d = nxt[s0, s1, 0] - m_0
                        buf0[s0, s1] = math.exp(d) if d > -745.0 else 0.0
                _step_lin_bwd_2d(
                    buf0,
                    buf1,
                    buf2,
                    col_a,
                    col_b,
                    kind0,
                    kind1,
                    S,
                    p_cstay0,
                    p_cswap0,
                    p_exit0,
                    p_diag0,
                    p_move0,
                    p_enter0,
                    p_cstay1,
                    p_cswap1,
                    p_exit1,
                    p_diag1,
                    p_move1,
                    p_enter1,
                )
                for r0 in range(n0):
                    for r1 in range(n1):
                        out[r0, r1, 0] = buf2[r0, r1]
            else:
                for r0 in range(n0):
                    for r1 in range(n1):
                        out[r0, r1, 0] = 0.0
            if m_1 > _NEG_GUARD:
                for s0 in range(n0):
                    for s1 in range(n1):
                        d = nxt[s0, s1, 1] - m_1
                        buf0[s0, s1] = math.exp(d) if d > -745.0 else 0.0
                _step_lin_bwd_2d(
                    buf0,
                    buf1,
                    buf2,
                    col_a,
                    col_b,
                    kind0,
                    kind1,
                    S,
                    p_cstay0,
                    p_cswap0,
                    p_exit0,
                    p_diag0,
                    p_move0,
                    p_enter0,
                    p_cstay1,
                    p_cswap1,
                    p_exit1,
                    p_diag1,
                    p_move1,
                    p_enter1,
                )
                for r0 in range(n0):
                    for r1 in range(n1):
                        e0 = out[r0, r1, 0]
                        e1 = buf2[r0, r1]
                        c0 = w00 * e0 + w01 * e1
                        c1 = w10 * e0 + w11 * e1
                        out[r0, r1, 0] = shift + math.log(c0) if c0 > 0.0 else NEG
                        out[r0, r1, 1] = shift + math.log(c1) if c1 > 0.0 else NEG
            else:
                for r0 in range(n0):
                    for r1 in range(n1):
                        e0 = out[r0, r1, 0]
                        c0 = w00 * e0
                        c1 = w10 * e0
                        out[r0, r1, 0] = shift + math.log(c0) if c0 > 0.0 else NEG
                        out[r0, r1, 1] = shift + math.log(c1) if c1 > 0.0 else NEG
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
            th0 = TGb[h, 0]
            th1 = TGb[h, 1]
            for s0 in range(n0):
                for s1 in range(n1):
                    n_0 = nxt[s0, s1, 0]
                    n_1 = nxt[s0, s1, 1]
                    v0 = n_0 + th0 if (n_0 > _NEG_GUARD and th0 > _NEG_GUARD) else NEG
                    v1 = n_1 + th1 if (n_1 > _NEG_GUARD and th1 > _NEG_GUARD) else NEG
                    v = _lse(v0, v1)
                    buf0[s0, s1] = v
                    if v > m_h:
                        m_h = v
        if m_h <= _NEG_GUARD:
            for r0 in range(n0):
                for r1 in range(n1):
                    out[r0, r1, h] = NEG
            continue
        if use_lin:
            for s0 in range(n0):
                for s1 in range(n1):
                    d = buf0[s0, s1] - m_h
                    buf0[s0, s1] = math.exp(d) if d > -745.0 else 0.0
            _step_lin_bwd_2d(
                buf0,
                buf1,
                buf2,
                col_a,
                col_b,
                kind0,
                kind1,
                S,
                p_cstay0,
                p_cswap0,
                p_exit0,
                p_diag0,
                p_move0,
                p_enter0,
                p_cstay1,
                p_cswap1,
                p_exit1,
                p_diag1,
                p_move1,
                p_enter1,
            )
            for r0 in range(n0):
                for r1 in range(n1):
                    v = buf2[r0, r1]
                    out[r0, r1, h] = m_h + math.log(v) if v > 0.0 else NEG
        else:
            _step_log_bwd_2d(buf0, buf1, buf2, pref, ubuf, T0, T1, b, kind0, kind1, S)
            for r0 in range(n0):
                for r1 in range(n1):
                    out[r0, r1, h] = buf2[r0, r1]


@kernel(overloads=_OVERLOADS["forward_backward"], cache=True, nogil=True)
def forward_backward(em, T0, T1, TG, anchor_bin, anchor_mask):
    """Posteriors post[b, s0, s1] (gauge summed). If anchor_bin >= 0, the state at that bin is restricted to
    anchor_mask[s0, s1] (True = allowed). The gauge starts at 0, as in the Viterbi block."""
    B, n0, n1, G = em.shape
    post = np.zeros((B, n0, n1))
    if B == 0:
        return post
    S = int(T0[0, 1])
    alpha = np.full((B, n0, n1, G), NEG)
    for s0 in range(n0):
        for s1 in range(n1):
            alpha[0, s0, s1, 0] = em[0, s0, s1, 0]
    if anchor_bin == 0:
        for s0 in range(n0):
            for s1 in range(n1):
                if not anchor_mask[s0, s1]:
                    for g in range(G):
                        alpha[0, s0, s1, g] = NEG
    step = np.empty((n0, n1, G))
    Bm = np.empty((n0, n1, G))
    buf0 = np.empty((n0, n1))
    buf1 = np.empty((n0, n1))
    buf2 = np.empty((n0, n1))
    col_a = np.empty(n1)
    col_b = np.empty(n1)
    pref = np.empty(S)
    ubuf = np.empty(S)
    p_diag0 = np.empty(S)
    p_move0 = np.empty(S)
    p_enter0 = np.empty(S)
    p_diag1 = np.empty(S)
    p_move1 = np.empty(S)
    p_enter1 = np.empty(S)
    for b in range(1, B):
        _step_fwd_into(
            alpha[b - 1],
            T0,
            T1,
            TG[b],
            b,
            G,
            step,
            Bm,
            buf0,
            buf1,
            buf2,
            col_a,
            col_b,
            pref,
            p_diag0,
            p_move0,
            p_enter0,
            p_diag1,
            p_move1,
            p_enter1,
        )
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    v = step[s0, s1, g] + em[b, s0, s1, g]
                    if b == anchor_bin and not anchor_mask[s0, s1]:
                        v = NEG
                    alpha[b, s0, s1, g] = v
    # Stream backward with a single [n0, n1, G] slice instead of allocating beta[B, n0, n1, G].
    beta_cur = np.zeros((n0, n1, G))
    nxt = step
    for b in range(B - 1, -1, -1):
        m_max = NEG
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    v = alpha[b, s0, s1, g] + beta_cur[s0, s1, g]
                    if v > m_max:
                        m_max = v
        if m_max > _NEG_GUARD:
            total = 0.0
            has_border = False
            border = POSTERIOR_LOG_FLOOR + 12.0
            for s0 in range(n0):
                for s1 in range(n1):
                    acc = 0.0
                    for g in range(G):
                        d = (alpha[b, s0, s1, g] + beta_cur[s0, s1, g]) - m_max
                        if d > POSTERIOR_LOG_FLOOR:
                            w = math.exp(d)
                            acc += w
                            total += w
                            if d <= border:
                                has_border = True
                    post[b, s0, s1] = acc
            inv_total = 1.0 / total
            if not has_border:
                for s0 in range(n0):
                    for s1 in range(n1):
                        post[b, s0, s1] *= inv_total
            else:
                z = m_max + math.log(total)
                for s0 in range(n0):
                    for s1 in range(n1):
                        acc = 0.0
                        for g in range(G):
                            v = alpha[b, s0, s1, g] + beta_cur[s0, s1, g]
                            if v - z > POSTERIOR_LOG_FLOOR:
                                acc += math.exp(v - m_max) * inv_total
                        post[b, s0, s1] = acc
        if b == 0:
            break
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    v = beta_cur[s0, s1, g] + em[b, s0, s1, g]
                    if b == anchor_bin and not anchor_mask[s0, s1]:
                        v = NEG
                    nxt[s0, s1, g] = v
        _step_bwd_into(
            nxt,
            T0,
            T1,
            TG[b],
            b,
            G,
            beta_cur,
            buf0,
            buf1,
            buf2,
            col_a,
            col_b,
            pref,
            ubuf,
            p_diag0,
            p_move0,
            p_enter0,
            p_diag1,
            p_move1,
            p_enter1,
        )
    return post


@kernel(overloads=_OVERLOADS["posterior_bins"], cache=True, nogil=True)
def posterior_bins(alpha, beta):
    """Posteriors post[b, s0, s1] (gauge summed) of the bins whose forward and backward messages are alpha[b] and
    beta[b] ([m, n0, n1, G] each); every bin is normalised by its own total."""
    B, n0, n1, G = alpha.shape
    post = np.zeros((B, n0, n1))
    for b in range(B):
        m_max = NEG
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    v = alpha[b, s0, s1, g] + beta[b, s0, s1, g]
                    if v > m_max:
                        m_max = v
        if m_max <= _NEG_GUARD:
            continue
        total = 0.0
        has_border = False
        border = POSTERIOR_LOG_FLOOR + 12.0
        for s0 in range(n0):
            for s1 in range(n1):
                acc = 0.0
                for g in range(G):
                    d = (alpha[b, s0, s1, g] + beta[b, s0, s1, g]) - m_max
                    if d > POSTERIOR_LOG_FLOOR:
                        w = math.exp(d)
                        acc += w
                        total += w
                        if d <= border:
                            has_border = True
                post[b, s0, s1] = acc
        inv_total = 1.0 / total
        if not has_border:
            for s0 in range(n0):
                for s1 in range(n1):
                    post[b, s0, s1] *= inv_total
        else:
            z = m_max + math.log(total)
            for s0 in range(n0):
                for s1 in range(n1):
                    acc = 0.0
                    for g in range(G):
                        v = alpha[b, s0, s1, g] + beta[b, s0, s1, g]
                        if v - z > POSTERIOR_LOG_FLOOR:
                            acc += math.exp(v - m_max) * inv_total
                    post[b, s0, s1] = acc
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
    alpha = np.full((B, n0, n1, G), NEG)
    beta = np.zeros((B, n0, n1, G))
    if B == 0:
        return alpha, beta
    S = int(T0[0, 1])
    for s0 in range(n0):
        for s1 in range(n1):
            alpha[0, s0, s1, 0] = em[0, s0, s1, 0]
    step = np.empty((n0, n1, G))
    Bm = np.empty((n0, n1, G))
    buf0 = np.empty((n0, n1))
    buf1 = np.empty((n0, n1))
    buf2 = np.empty((n0, n1))
    col_a = np.empty(n1)
    col_b = np.empty(n1)
    pref = np.empty(S)
    ubuf = np.empty(S)
    p_diag0 = np.empty(S)
    p_move0 = np.empty(S)
    p_enter0 = np.empty(S)
    p_diag1 = np.empty(S)
    p_move1 = np.empty(S)
    p_enter1 = np.empty(S)
    for b in range(1, B):
        _step_fwd_into(
            alpha[b - 1],
            T0,
            T1,
            TG[b],
            b,
            G,
            step,
            Bm,
            buf0,
            buf1,
            buf2,
            col_a,
            col_b,
            pref,
            p_diag0,
            p_move0,
            p_enter0,
            p_diag1,
            p_move1,
            p_enter1,
        )
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    alpha[b, s0, s1, g] = step[s0, s1, g] + em[b, s0, s1, g]
    nxt = step
    for b in range(B - 2, -1, -1):
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    nxt[s0, s1, g] = beta[b + 1, s0, s1, g] + em[b + 1, s0, s1, g]
        _step_bwd_into(
            nxt,
            T0,
            T1,
            TG[b + 1],
            b + 1,
            G,
            beta[b],
            buf0,
            buf1,
            buf2,
            col_a,
            col_b,
            pref,
            ubuf,
            p_diag0,
            p_move0,
            p_enter0,
            p_diag1,
            p_move1,
            p_enter1,
        )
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
    step = np.empty((n0, n1, G))
    Bm = np.empty((n0, n1, G))
    buf0 = np.empty((n0, n1))
    buf1 = np.empty((n0, n1))
    buf2 = np.empty((n0, n1))
    col_a = np.empty(n1)
    col_b = np.empty(n1)
    pref = np.empty(S)
    p_diag0 = np.empty(S)
    p_move0 = np.empty(S)
    p_enter0 = np.empty(S)
    p_diag1 = np.empty(S)
    p_move1 = np.empty(S)
    p_enter1 = np.empty(S)
    last = prev
    for b in range(lo, hi):
        _step_fwd_into(
            last,
            T0,
            T1,
            TG[b],
            b,
            G,
            step,
            Bm,
            buf0,
            buf1,
            buf2,
            col_a,
            col_b,
            pref,
            p_diag0,
            p_move0,
            p_enter0,
            p_diag1,
            p_move1,
            p_enter1,
        )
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
    nxt = np.empty((n0, n1, G))
    buf0 = np.empty((n0, n1))
    buf1 = np.empty((n0, n1))
    buf2 = np.empty((n0, n1))
    col_a = np.empty(n1)
    col_b = np.empty(n1)
    pref = np.empty(S)
    ubuf = np.empty(S)
    p_diag0 = np.empty(S)
    p_move0 = np.empty(S)
    p_enter0 = np.empty(S)
    p_diag1 = np.empty(S)
    p_move1 = np.empty(S)
    p_enter1 = np.empty(S)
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
        _step_bwd_into(
            nxt,
            T0,
            T1,
            TG[b + 1],
            b + 1,
            G,
            out[b - lo],
            buf0,
            buf1,
            buf2,
            col_a,
            col_b,
            pref,
            ubuf,
            p_diag0,
            p_move0,
            p_enter0,
            p_diag1,
            p_move1,
            p_enter1,
        )
    return out


@kernel(overloads=_OVERLOADS["_flip_pair"], cache=True, nogil=True)
def _flip_pair(f1x, f1y, keep, epsilon, q0, q1, q2, g0, g1, g2, weight, out, i, retained, allele_misread):
    """Adds weight x the ordered allele posterior of one label pair (P(homologue 0 carries allele 1) = f1x, homologue
    1: f1y), with independent per-homologue flips, given the site's reads to out[:, i] (site_posteriors' law: each
    homologue departs independently with e = 1 - sqrt(1 - epsilon) to an allele drawn from the site's cohort ALT
    frequency q2 + q1 / 2, so the pair departs with probability epsilon)."""
    e = 1.0 - math.sqrt(1.0 - epsilon)
    a = 1.0 - e
    pi1 = q2 + 0.5 * q1
    pi0 = 1.0 - pi1
    h00 = a * (1.0 - f1x) + e * pi0
    h01 = a * f1x + e * pi1
    h10 = a * (1.0 - f1y) + e * pi0
    h11 = a * f1y + e * pi1
    if allele_misread == 0.0:
        w00 = h00 * h10 * g0
        w01 = h00 * h11 * g1
        w10 = h01 * h10 * g1
        w11 = h01 * h11 * g2
    else:
        # The part where neither homologue departs reads through the misread channel; any departure, the raw
        # likelihoods (as for the pair-level law it replaces).
        t0, t1, t2 = retained
        l00 = a * a * (1.0 - f1x) * (1.0 - f1y)
        l01 = a * a * (1.0 - f1x) * f1y
        l10 = a * a * f1x * (1.0 - f1y)
        l11 = a * a * f1x * f1y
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
    only pairs of two flipped labels one by one. O(m S^2) additions and O(m (4 + 4 F + F^2)) normalisations for F
    flipped labels at the site.
    """
    S = P.shape[1]
    m = site_bin.shape[0]
    out = np.zeros((4, m))
    if m == 0 or S == 0:
        return out
    b_min = site_bin[0]
    b_max = site_bin[0]
    for i in range(1, m):
        b = site_bin[i]
        if b < b_min:
            b_min = b
        if b > b_max:
            b_max = b
    nb = b_max - b_min + 1
    used = np.zeros(nb, dtype=np.bool_)
    for i in range(m):
        used[site_bin[i] - b_min] = True
    # Precompute per-bin CSR nonzero state-pair indices and sorted active state lists once per used bin.
    indptr = np.zeros(nb + 1, dtype=np.int64)
    act_ptr = np.zeros(nb + 1, dtype=np.int64)
    state_seen = np.zeros(S, dtype=np.bool_)
    nnz = 0
    n_act = 0
    for k in range(nb):
        if used[k]:
            b = b_min + k
            for x in range(S):
                state_seen[x] = False
            for x in range(S):
                for y in range(S):
                    if P[b, x, y] != 0.0:
                        nnz += 1
                        state_seen[x] = True
                        state_seen[y] = True
            for x in range(S):
                if state_seen[x]:
                    n_act += 1
        indptr[k + 1] = nnz
        act_ptr[k + 1] = n_act
    nz_x = np.empty(nnz, dtype=np.int64)
    nz_y = np.empty(nnz, dtype=np.int64)
    nz_p = np.empty(nnz, dtype=np.float64)
    act_states = np.empty(n_act, dtype=np.int64)
    pos = 0
    apos = 0
    for k in range(nb):
        if not used[k]:
            continue
        b = b_min + k
        for x in range(S):
            state_seen[x] = False
        for x in range(S):
            for y in range(S):
                p = P[b, x, y]
                if p != 0.0:
                    nz_x[pos] = x
                    nz_y[pos] = y
                    nz_p[pos] = p
                    pos += 1
                    state_seen[x] = True
                    state_seen[y] = True
        for x in range(S):
            if state_seen[x]:
                act_states[apos] = x
                apos += 1
    mass = np.zeros(4)
    flip = np.zeros(S)
    side0 = np.zeros((S, 2))  # flipped label on homologue 0, mass by homologue 1's allele
    side1 = np.zeros((S, 2))  # flipped label on homologue 1, mass by homologue 0's allele
    keep = 1.0 - epsilon
    for i in range(m):
        k = site_bin[i] - b_min
        p_lo = indptr[k]
        p_hi = indptr[k + 1]
        if p_lo == p_hi:
            continue
        a_lo = act_ptr[k]
        a_hi = act_ptr[k + 1]
        mass[0] = 0.0
        mass[1] = 0.0
        mass[2] = 0.0
        mass[3] = 0.0
        g0 = float(gl[i, 0])
        g1 = float(gl[i, 1])
        g2 = float(gl[i, 2])
        retained = misread_unordered(g0, g1, g2, allele_misread)
        q0 = cohort[i, 0]
        q1 = cohort[i, 1]
        q2 = cohort[i, 2]
        for ap in range(a_lo, a_hi):
            u = act_states[ap]
            flip[u] = flips[u, i]
            side0[u, 0] = 0.0
            side0[u, 1] = 0.0
            side1[u, 0] = 0.0
            side1[u, 1] = 0.0
        for t in range(2):
            os_u = own_state[t, i]
            if os_u >= 0:
                flip[os_u] = own_flip[t, i]
        for idx in range(p_lo, p_hi):
            x = nz_x[idx]
            ax = alleles[x, i]
            if ax < 0:
                continue
            y = nz_y[idx]
            ay = alleles[y, i]
            if ay < 0:
                continue
            dx = flip[x]
            dy = flip[y]
            p = nz_p[idx]
            if dx == 0.0:
                if dy == 0.0:
                    mass[2 * ax + ay] += p
                else:
                    side1[y, ax] += p
            elif dy == 0.0:
                side0[x, ay] += p
            else:
                _flip_pair(
                    dx if ax == 0 else 1.0 - dx, dy if ay == 0 else 1.0 - dy, keep, epsilon, q0, q1, q2, g0, g1,
                    g2, p, out, i, retained, allele_misread
                )
        for ap in range(a_lo, a_hi):
            x = act_states[ap]
            dx = flip[x]
            if dx == 0.0 or alleles[x, i] < 0:
                continue
            f1 = dx if alleles[x, i] == 0 else 1.0 - dx  # P(the flipped label's homologue carries allele 1)
            for c in range(2):
                if side0[x, c] != 0.0:
                    _flip_pair(f1, float(c), keep, epsilon, q0, q1, q2, g0, g1, g2, side0[x, c], out, i, retained, allele_misread)
                if side1[x, c] != 0.0:
                    _flip_pair(float(c), f1, keep, epsilon, q0, q1, q2, g0, g1, g2, side1[x, c], out, i, retained, allele_misread)
        for h in range(4):
            if mass[h] == 0.0:
                continue
            _flip_pair(float(h // 2), float(h % 2), keep, epsilon, q0, q1, q2, g0, g1, g2,
                       mass[h], out, i, retained, allele_misread)
    return out


@kernel(overloads=_OVERLOADS["site_calls"], cache=True, nogil=True)
def site_calls(genotype, ordered, tau_g, tau_p, calls, undetermined, scores):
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
        if scores is not None:
            scores[0, i] = maximum_genotype
            scores[1, i] = maximum_phase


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


@kernel(overloads=_OVERLOADS["orientation"], cache=True, nogil=True)
def orientation(ordered, site_bin, tau_g, B):
    """float64 [B]: per bin, the median over its sites (``site_bin``, a bin's sites consecutive) with P(heterozygous)
    >= tau_g under the ordered allele posteriors ``ordered`` [4, m] of the orientation certainty max(P01, P10) /
    (P01 + P10); NaN in a bin without such a site."""
    out = np.full(B, np.nan)
    certainty = np.empty(len(site_bin))
    used = 0
    last = -1
    for i in range(len(site_bin)):
        het = ordered[1, i] + ordered[2, i]
        if het >= tau_g:
            b = site_bin[i]
            if b != last and used:
                out[last] = np.median(certainty[:used])
                used = 0
            last = b
            certainty[used] = max(ordered[1, i], ordered[2, i]) / het
            used += 1
    if used:
        out[last] = np.median(certainty[:used])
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
