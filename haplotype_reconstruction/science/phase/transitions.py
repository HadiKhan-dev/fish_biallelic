"""Shared zero-allocation 2D factored meiosis/copying transition kernels for family phase.

Both bin-level release (``release_kernels.py``) and site-level switch-zone refinement
(``gauge_fb.py``, ``switch_refine.py``) advance diploid slot states
``(s0, s1)`` under independent per-slot transitions:
  - ``kind == 0`` (free slot, ``n = S``): label stay/move copying transitions.
  - ``kind == 1`` (linked slot, ``n = S + 2``): two parental-copy states ``0, 1``
    coupled by meiosis and continuous-time non-copy failure entry/exit to the ``S``
    bottom states ``2 .. S + 1``.

Inner 1D and scalar helpers are decorated with ``inline="always"`` so LLVM eliminates
per-row/per-cell overhead, while the 2D entry points are compiled once and shared across
callers to avoid LLVM IR bloat during cold JIT.

Two mathematically paired 2D families are intentionally retained side by side:
  - Packed general transitions (``LinSlot`` / ``LogSlot``, ``step_{lin,log}_{fwd,bwd}_2d``) for
    bin-level release, where ``T0 != T1`` carry per-label ``(lstay[l], lmove[l], ldest[l])`` vectors.
  - Homogeneous scalar-rate transitions (``step_lin_rates_{fwd,bwd}_2d`` and ``LogRateSlot`` /
    ``step_log_rates_{fwd,bwd}_2d``) for site-level switch-zone refinement, where scalar
    ``(r_meiosis, rho_copy, alpha_e, beta_e)`` and a single destination vector ``pi``/``ldest``
    avoid materialising 6 per-edge arrays, halve rank-1 inner-loop multiplies/dot products
    (1.45-2.32x faster at K=5..30), avoid exclusive prefix/suffix sums (~1.96x faster in log
    space at K=30), and preserve bit-exact float64 parity.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from numba import types as nt

from ...core.kernels import kernel, overload_table, sigs
from ...core.numerics import log_add
from .parameters import IMPOSSIBLE_LOG_WEIGHT, NOT_COPY_TRANSITION_MINIMUM

NEG = IMPOSSIBLE_LOG_WEIGHT
LOG_HALF = math.log(0.5)
ONE_MINUS_EPS = float(np.nextafter(1.0, 0.0))


def namedtuple_type(cls: type, spec: str) -> Any:
    """Build the exact Numba ``NamedTuple`` / ``NamedUniTuple`` type for ``cls`` from a DSL ``sigs`` spec."""
    return nt.BaseTuple.from_types(sigs(spec)[0], pyclass=cls)


class LinSlot(NamedTuple):
    """Per-edge linear-space diagonal + rank-1/rank-2 transition coefficients for one homologue slot."""

    kind: Any
    c_stay: Any
    c_swap: Any
    exit_w: Any
    diag: Any
    move: Any
    enter: Any


class LogSlot(NamedTuple):
    """Per-edge log-space transition coefficients for one homologue slot (exclusive ``lstay`` / ``lmove``)."""

    kind: Any
    c_stay: Any
    c_swap: Any
    l_ain: Any
    l_exit: Any
    l_bstay: Any
    lstay: Any
    lmove: Any
    ldest: Any


class LogRateSlot(NamedTuple):
    """Per-edge inclusive log-space transition coefficients ``(1 - rho) I + rho 1 pi^T`` for one slot.

    Used by site-level switch-zone refinement where scalar ``(r_meiosis, rho_copy)`` yield exact
    single-pass inclusive log-sum-exp without exclusive prefix/suffix sums (nearly 2x faster at K=30).
    """

    kind: Any
    cstay: Any
    cmove: Any
    l_ain: Any
    l_cstay: Any
    l_cswap: Any
    l_exit: Any
    l_nc_stay: Any
    l_nc_move: Any
    ldest: Any


_LIN_SLOT_T = namedtuple_type(LinSlot, "i64, f64*3, f64[1]*3")
_LOG_SLOT_T = namedtuple_type(LogSlot, "i64, f64*5, f64[1]*3")
_LOG_RATE_SLOT_T = namedtuple_type(LogRateSlot, "i64, f64*8, f64[1]")

_OVERLOADS = overload_table(
    {
        "failure_edge_params": "f64*3",
        "guarded_add": "f64*3",
        "guarded_add3": "f64*4",
        "_fast_log_add": "f64*3",
        "is_identity_gauge": "f64*5",
        "mix_gauge_log_pair": "f64*7",
        "lin_slot_from_packed": "f64[2], i64, f64[1]*3",
        "log_slot_from_packed": "f64[2], i64",
        "log_rate_slots": "i64*2, f64*5, f64[1], f64",
        "step_lin_fwd_2d": "f64[2]*3, f64[1]*2, i64, LIN, LIN",
        "step_lin_bwd_2d": "f64[2]*3, f64[1]*2, i64, LIN, LIN",
        "step_lin_rates_fwd_2d": "f64[2]*3, f64[1]*2, i64*2, f64*4, f64[1]",
        "step_lin_rates_bwd_2d": "f64[2]*3, f64[1]*2, i64*2, f64*4, f64[1]",
        "_step_log_fwd_1d": (
            "f64[1], f64[1], f64[1], i64, i64, f64*5, f64[1]*3, f64",
            "f64[1]:A, f64[1]:A, f64[1], i64, i64, f64*5, f64[1]*3, f64",
        ),
        "_step_log_bwd_1d": (
            "f64[1], f64[1], f64[1], f64[1], i64, i64, f64*5, f64[1]*3, f64",
            "f64[1]:A, f64[1]:A, f64[1], f64[1], i64, i64, f64*5, f64[1]*3, f64",
        ),
        "_step_log_rates_fwd_1d": (
            "f64[1], f64[1], i64, i64, f64*8, f64[1], f64",
            "f64[1]:A, f64[1]:A, i64, i64, f64*8, f64[1], f64",
        ),
        "_step_log_rates_bwd_1d": (
            "f64[1], f64[1], i64, i64, f64*8, f64[1], f64",
            "f64[1]:A, f64[1]:A, i64, i64, f64*8, f64[1], f64",
        ),
        "step_log_fwd_2d": "f64[2]*3, f64[1], i64, LOG, LOG, f64",
        "step_log_bwd_2d": "f64[2]*3, f64[1]*2, i64, LOG, LOG, f64",
        "step_log_rates_fwd_2d": "f64[2]*3, i64, LOGR, LOGR, f64",
        "step_log_rates_bwd_2d": "f64[2]*3, i64, LOGR, LOGR, f64",
    },
    LIN=_LIN_SLOT_T,
    LOG=_LOG_SLOT_T,
    LOGR=_LOG_RATE_SLOT_T,
)


@kernel(overloads=_OVERLOADS["failure_edge_params"], cache=True, inline="always", nogil=True)
def failure_edge_params(d_edge, failure_rate, failure_length):
    """Return ``(alpha_e, beta_e)`` for the continuous-time non-copy failure chain across ``d_edge`` Morgans."""
    lam = failure_rate
    mu = 1.0 / failure_length
    rate_sum = lam + mu
    share = lam / rate_sum
    z = -math.expm1(-rate_sum * d_edge)
    if z < NOT_COPY_TRANSITION_MINIMUM:
        z = NOT_COPY_TRANSITION_MINIMUM
    alpha_e = share * z
    if alpha_e >= ONE_MINUS_EPS:
        alpha_e = ONE_MINUS_EPS
    beta_e = (1.0 - share) * z
    if beta_e >= ONE_MINUS_EPS:
        beta_e = ONE_MINUS_EPS
    return alpha_e, beta_e


@kernel(overloads=_OVERLOADS["guarded_add"], cache=True, inline="always", nogil=True)
def guarded_add(a, b, neg_guard):
    """Return ``a + b`` when both operands exceed ``neg_guard``, else ``NEG``."""
    return a + b if (a > neg_guard and b > neg_guard) else NEG


@kernel(overloads=_OVERLOADS["guarded_add3"], cache=True, inline="always", nogil=True)
def guarded_add3(a, b, c, neg_guard):
    """Return ``a + (b + c)`` when all three operands exceed ``neg_guard``, else ``NEG``."""
    return a + (b + c) if (a > neg_guard and b > neg_guard and c > neg_guard) else NEG


@kernel(overloads=_OVERLOADS["_fast_log_add"], cache=True, inline="always", nogil=True)
def _fast_log_add(a, b, neg_guard):
    """Pure log-space ``log(exp(a) + exp(b))`` skipping transcendentals when ``|a - b| >= 45`` (``exp(-45) < 3e-20``)."""
    if a <= neg_guard:
        return b if b > neg_guard else NEG
    if b <= neg_guard:
        return a
    if a >= b:
        d = b - a
        return a if d <= -45.0 else a + math.log1p(math.exp(d))
    d = a - b
    return b if d <= -45.0 else b + math.log1p(math.exp(d))


@kernel(overloads=_OVERLOADS["is_identity_gauge"], cache=True, inline="always", nogil=True)
def is_identity_gauge(t00, t01, t10, t11, neg_guard):
    """Return True when a 2x2 log gauge matrix equals the identity ``[[0, NEG], [NEG, 0]]``."""
    return t01 <= neg_guard and t10 <= neg_guard and t00 == 0.0 and t11 == 0.0


@kernel(overloads=_OVERLOADS["mix_gauge_log_pair"], cache=True, inline="always", nogil=True)
def mix_gauge_log_pair(a0, a1, t00, t10, t01, t11, neg_guard):
    """Compute ``(logsumexp(a0 + t00, a1 + t10), logsumexp(a0 + t01, a1 + t11))``."""
    o0 = log_add(guarded_add(a0, t00, neg_guard), guarded_add(a1, t10, neg_guard))
    o1 = log_add(guarded_add(a0, t01, neg_guard), guarded_add(a1, t11, neg_guard))
    return o0, o1


@kernel(overloads=_OVERLOADS["lin_slot_from_packed"], cache=True, inline="always", nogil=True)
def lin_slot_from_packed(T, b, diag, move, enter):
    """Extract non-negative ``LinSlot`` weights for bin ``b`` from a packed transition table ``T``."""
    kind = np.int64(int(T[0, 0]))
    S = int(T[0, 1])
    if kind == 0:
        for l in range(S):
            ls = T[b, 8 + l]
            lm = T[b, 8 + S + l]
            move[l] = math.exp(lm)
            diag[l] = -math.expm1(lm - ls) * math.exp(ls)
        return LinSlot(kind, 0.0, 0.0, 0.0, diag, move, enter)
    p_cstay = math.exp(T[b, 1])
    p_cswap = math.exp(T[b, 2])
    p_ain = math.exp(T[b, 3])
    p_exit = math.exp(T[b, 4])
    p_bstay = math.exp(T[b, 5])
    for l in range(S):
        ls = T[b, 8 + l]
        lm = T[b, 8 + S + l]
        move[l] = p_bstay * math.exp(lm)
        diag[l] = p_bstay * (-math.expm1(lm - ls) * math.exp(ls))
        enter[l] = p_ain * T[0, 8 + S + l]
    return LinSlot(kind, p_cstay, p_cswap, p_exit, diag, move, enter)


@kernel(overloads=_OVERLOADS["log_slot_from_packed"], cache=True, inline="always", nogil=True)
def log_slot_from_packed(T, b):
    """Build a zero-copy ``LogSlot`` view for bin ``b`` of a packed transition table ``T``."""
    kind = np.int64(int(T[0, 0]))
    S = int(T[0, 1])
    lstay = T[b, 8 : 8 + S]
    lmove = T[b, 8 + S : 8 + 2 * S]
    ldest = T[0, 8 : 8 + S]
    if kind == 0:
        return LogSlot(kind, NEG, NEG, NEG, NEG, NEG, lstay, lmove, ldest)
    return LogSlot(kind, T[b, 1], T[b, 2], T[b, 3], T[b, 4], T[b, 5], lstay, lmove, ldest)


@kernel(overloads=_OVERLOADS["log_rate_slots"], cache=True, inline="always", nogil=True)
def log_rate_slots(kind0, kind1, r_meiosis, rho_copy, d_edge, failure_rate, failure_length, ldest, neg_guard):
    """Build ``(slot0, slot1)`` inclusive ``LogRateSlot``s directly from scalar rates (zero scratch arrays)."""
    cstay = math.log1p(-rho_copy) if rho_copy < 1.0 else NEG
    cmove = math.log(rho_copy) if rho_copy > 0.0 else NEG
    l_ain = l_cstay = l_cswap = l_exit = l_nc_stay = l_nc_move = NEG
    if kind0 == 1 or kind1 == 1:
        mstay = math.log1p(-r_meiosis) if r_meiosis < 1.0 else NEG
        mmove = math.log(r_meiosis) if r_meiosis > 0.0 else NEG
        alpha_e, beta_e = failure_edge_params(d_edge, failure_rate, failure_length)
        l_ain = math.log(alpha_e) if alpha_e > 0.0 else NEG
        astay = math.log1p(-alpha_e) if alpha_e > 0.0 else 0.0
        bout = math.log(beta_e) if beta_e > 0.0 else NEG
        bstay = math.log1p(-beta_e) if beta_e > 0.0 else 0.0
        l_cstay = guarded_add(astay, mstay, neg_guard)
        l_cswap = guarded_add(astay, mmove, neg_guard)
        l_exit = guarded_add(bout, LOG_HALF, neg_guard)
        l_nc_stay = guarded_add(bstay, cstay, neg_guard)
        l_nc_move = guarded_add(bstay, cmove, neg_guard)
    slot0 = LogRateSlot(kind0, cstay, cmove, l_ain, l_cstay, l_cswap, l_exit, l_nc_stay, l_nc_move, ldest)
    slot1 = LogRateSlot(kind1, cstay, cmove, l_ain, l_cstay, l_cswap, l_exit, l_nc_stay, l_nc_move, ldest)
    return slot0, slot1


@kernel(overloads=_OVERLOADS["step_lin_fwd_2d"], cache=True, nogil=True)
def step_lin_fwd_2d(src, tmp, dst, col_a, col_b, S, slot0, slot1):
    """Zero-allocation ``O(n0 * n1)`` linear-space forward transition (100% unit-stride inner loops)."""
    n0, n1 = src.shape
    # Pass 1: Axis 0 (r0 -> s0), unit-stride along r1
    p_diag0, p_move0, p_enter0 = slot0.diag, slot0.move, slot0.enter
    if slot0.kind == 0:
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
            tmp[0, r1] = slot0.c_stay * v0 + slot0.c_swap * v1 + slot0.exit_w * vf
            tmp[1, r1] = slot0.c_swap * v0 + slot0.c_stay * v1 + slot0.exit_w * vf
            col_b[r1] = v0 + v1
        for l in range(S):
            s0 = 2 + l
            pd = p_diag0[l]
            pm = p_move0[l]
            pe = p_enter0[l]
            for r1 in range(n1):
                tmp[s0, r1] = pd * src[s0, r1] + pm * col_a[r1] + pe * col_b[r1]

    # Pass 2: Axis 1 (r1 -> s1), unit-stride along s1
    p_diag1, p_move1, p_enter1 = slot1.diag, slot1.move, slot1.enter
    if slot1.kind == 0:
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
            dst[s0, 0] = slot1.c_stay * v0 + slot1.c_swap * v1 + slot1.exit_w * vf
            dst[s0, 1] = slot1.c_swap * v0 + slot1.c_stay * v1 + slot1.exit_w * vf
            for l in range(S):
                dst[s0, 2 + l] = p_diag1[l] * tmp[s0, 2 + l] + p_move1[l] * vf + p_enter1[l] * vc


@kernel(overloads=_OVERLOADS["step_lin_bwd_2d"], cache=True, nogil=True)
def step_lin_bwd_2d(src, tmp, dst, col_a, col_b, S, slot0, slot1):
    """Zero-allocation ``O(n0 * n1)`` linear-space backward (adjoint) transition (100% unit-stride inner loops)."""
    n0, n1 = src.shape
    # Pass 1: Axis 1 adjoint (s1 -> r1)
    p_diag1, p_move1, p_enter1 = slot1.diag, slot1.move, slot1.enter
    if slot1.kind == 0:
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
            tmp[s0, 0] = slot1.c_stay * w0 + slot1.c_swap * w1 + we
            tmp[s0, 1] = slot1.c_swap * w0 + slot1.c_stay * w1 + we
            mv = slot1.exit_w * (w0 + w1) + wm
            for l in range(S):
                tmp[s0, 2 + l] = p_diag1[l] * src[s0, 2 + l] + mv

    # Pass 2: Axis 0 adjoint (s0 -> r0), unit-stride along r1
    p_diag0, p_move0, p_enter0 = slot0.diag, slot0.move, slot0.enter
    if slot0.kind == 0:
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
            dst[0, r1] = slot0.c_stay * w0 + slot0.c_swap * w1 + col_b[r1]
            dst[1, r1] = slot0.c_swap * w0 + slot0.c_stay * w1 + col_b[r1]
            col_a[r1] += slot0.exit_w * (w0 + w1)
        for l in range(S):
            r0 = 2 + l
            pd = p_diag0[l]
            for r1 in range(n1):
                dst[r0, r1] = pd * tmp[r0, r1] + col_a[r1]


@kernel(overloads=_OVERLOADS["step_lin_rates_fwd_2d"], cache=True, nogil=True)
def step_lin_rates_fwd_2d(src, tmp, dst, col_a, col_b, kind0, kind1, r_meiosis, rho_copy, alpha_e, beta_e, pi):
    """Zero-allocation ``O(n0 * n1)`` scalar-rate linear forward transition (100% unit-stride, single ``pi`` vector)."""
    n0, n1 = src.shape
    S = len(pi)
    f_stay = 1.0 - rho_copy
    c_stay = (1.0 - alpha_e) * (1.0 - r_meiosis)
    c_swap = (1.0 - alpha_e) * r_meiosis
    half_beta = 0.5 * beta_e
    nc_stay = (1.0 - beta_e) * f_stay
    nc_move = (1.0 - beta_e) * rho_copy

    # Pass 1: Axis 0 (s0 -> t0), unit-stride along s1
    if kind0 == 0:
        for s1 in range(n1):
            col_a[s1] = 0.0
        for s0 in range(n0):
            for s1 in range(n1):
                col_a[s1] += src[s0, s1]
        for s1 in range(n1):
            col_a[s1] *= rho_copy
        for t0 in range(n0):
            p_t = pi[t0]
            for s1 in range(n1):
                tmp[t0, s1] = f_stay * src[t0, s1] + p_t * col_a[s1]
    else:
        for s1 in range(n1):
            col_a[s1] = 0.0
        for s0 in range(2, n0):
            for s1 in range(n1):
                col_a[s1] += src[s0, s1]
        for s1 in range(n1):
            v0 = src[0, s1]
            v1 = src[1, s1]
            vf = col_a[s1]
            tmp[0, s1] = c_stay * v0 + c_swap * v1 + half_beta * vf
            tmp[1, s1] = c_swap * v0 + c_stay * v1 + half_beta * vf
            col_b[s1] = alpha_e * (v0 + v1) + nc_move * vf
        for l in range(S):
            p_l = pi[l]
            t0 = 2 + l
            for s1 in range(n1):
                tmp[t0, s1] = nc_stay * src[t0, s1] + p_l * col_b[s1]

    # Pass 2: Axis 1 (s1 -> t1), unit-stride along t1
    if kind1 == 0:
        for t0 in range(n0):
            tot = 0.0
            for s1 in range(n1):
                tot += tmp[t0, s1]
            rt = rho_copy * tot
            for t1 in range(n1):
                dst[t0, t1] = f_stay * tmp[t0, t1] + rt * pi[t1]
    else:
        for t0 in range(n0):
            v0 = tmp[t0, 0]
            v1 = tmp[t0, 1]
            vf = 0.0
            for s1 in range(2, n1):
                vf += tmp[t0, s1]
            dst[t0, 0] = c_stay * v0 + c_swap * v1 + half_beta * vf
            dst[t0, 1] = c_swap * v0 + c_stay * v1 + half_beta * vf
            mv = alpha_e * (v0 + v1) + nc_move * vf
            for l in range(S):
                dst[t0, 2 + l] = nc_stay * tmp[t0, 2 + l] + mv * pi[l]


@kernel(overloads=_OVERLOADS["step_lin_rates_bwd_2d"], cache=True, nogil=True)
def step_lin_rates_bwd_2d(src, tmp, dst, col_a, col_b, kind0, kind1, r_meiosis, rho_copy, alpha_e, beta_e, pi):
    """Zero-allocation ``O(n0 * n1)`` scalar-rate linear backward (adjoint) transition (100% unit-stride)."""
    n0, n1 = src.shape
    S = len(pi)
    f_stay = 1.0 - rho_copy
    c_stay = (1.0 - alpha_e) * (1.0 - r_meiosis)
    c_swap = (1.0 - alpha_e) * r_meiosis
    half_beta = 0.5 * beta_e
    nc_stay = (1.0 - beta_e) * f_stay
    nc_move = (1.0 - beta_e) * rho_copy

    # Pass 1: Axis 1 adjoint (t1 -> s1)
    if kind1 == 0:
        for t0 in range(n0):
            wpi = 0.0
            for t1 in range(n1):
                wpi += pi[t1] * src[t0, t1]
            rw = rho_copy * wpi
            for s1 in range(n1):
                tmp[t0, s1] = f_stay * src[t0, s1] + rw
    else:
        for t0 in range(n0):
            w0 = src[t0, 0]
            w1 = src[t0, 1]
            wpi = 0.0
            for l in range(S):
                wpi += pi[l] * src[t0, 2 + l]
            aw = alpha_e * wpi
            tmp[t0, 0] = c_stay * w0 + c_swap * w1 + aw
            tmp[t0, 1] = c_swap * w0 + c_stay * w1 + aw
            mv = half_beta * (w0 + w1) + nc_move * wpi
            for l in range(S):
                tmp[t0, 2 + l] = nc_stay * src[t0, 2 + l] + mv

    # Pass 2: Axis 0 adjoint (t0 -> s0), unit-stride along s1
    if kind0 == 0:
        for s1 in range(n1):
            col_a[s1] = 0.0
        for t0 in range(n0):
            p_t = pi[t0]
            for s1 in range(n1):
                col_a[s1] += p_t * tmp[t0, s1]
        for s1 in range(n1):
            col_a[s1] *= rho_copy
        for s0 in range(n0):
            for s1 in range(n1):
                dst[s0, s1] = f_stay * tmp[s0, s1] + col_a[s1]
    else:
        for s1 in range(n1):
            col_a[s1] = 0.0
        for l in range(S):
            p_l = pi[l]
            t0 = 2 + l
            for s1 in range(n1):
                col_a[s1] += p_l * tmp[t0, s1]
        for s1 in range(n1):
            w0 = tmp[0, s1]
            w1 = tmp[1, s1]
            wpi = col_a[s1]
            aw = alpha_e * wpi
            dst[0, s1] = c_stay * w0 + c_swap * w1 + aw
            dst[1, s1] = c_swap * w0 + c_stay * w1 + aw
            col_b[s1] = half_beta * (w0 + w1) + nc_move * wpi
        for s0 in range(2, n0):
            for s1 in range(n1):
                dst[s0, s1] = nc_stay * tmp[s0, s1] + col_b[s1]


@kernel(overloads=_OVERLOADS["_step_log_fwd_1d"], cache=True, inline="always", nogil=True)
def _step_log_fwd_1d(src, dst, pref, S, kind, c_stay, c_swap, l_ain, l_exit, l_bstay, lstay, lmove, ldest, neg_guard):
    """Exact ``O(n)`` prefix/suffix log-space 1D forward slot transition into ``dst`` (always writes every entry)."""
    if S > 0:
        pref[0] = NEG
    if kind == 0:
        for r in range(S - 1):
            pref[r + 1] = log_add(pref[r], src[r])
        suff = NEG
        for s in range(S - 1, -1, -1):
            sv = src[s]
            other = log_add(pref[s], suff)
            stay_v = guarded_add(sv, lstay[s], neg_guard)
            move_v = guarded_add(other, lmove[s], neg_guard)
            dst[s] = log_add(stay_v, move_v)
            suff = log_add(suff, sv)
        return
    a0 = src[0]
    a1 = src[1]
    l_c = log_add(a0, a1)
    l_f = NEG
    if S > 0:
        for k in range(S - 1):
            pref[k + 1] = log_add(pref[k], src[2 + k])
        l_f = log_add(pref[S - 1], src[2 + S - 1])
    from_f = guarded_add(l_f, l_exit, neg_guard)
    dst[0] = log_add(log_add(guarded_add(a0, c_stay, neg_guard), guarded_add(a1, c_swap, neg_guard)), from_f)
    dst[1] = log_add(log_add(guarded_add(a0, c_swap, neg_guard), guarded_add(a1, c_stay, neg_guard)), from_f)
    from_c = guarded_add(l_c, l_ain, neg_guard)
    suff = NEG
    for l in range(S - 1, -1, -1):
        s = 2 + l
        sv = src[s]
        other = log_add(pref[l], suff)
        stay_v = guarded_add3(sv, l_bstay, lstay[l], neg_guard)
        move_v = guarded_add3(other, l_bstay, lmove[l], neg_guard)
        ent_v = guarded_add(from_c, ldest[l], neg_guard)
        dst[s] = log_add(log_add(stay_v, move_v), ent_v)
        suff = log_add(suff, sv)


@kernel(overloads=_OVERLOADS["_step_log_bwd_1d"], cache=True, inline="always", nogil=True)
def _step_log_bwd_1d(src, dst, pref, ubuf, S, kind, c_stay, c_swap, l_ain, l_exit, l_bstay, lstay, lmove, ldest, neg_guard):
    """Exact ``O(n)`` prefix/suffix log-space 1D backward (adjoint) slot transition into ``dst``."""
    if S > 0:
        pref[0] = NEG
    if kind == 0:
        for s in range(S):
            u = guarded_add(lmove[s], src[s], neg_guard)
            ubuf[s] = u
            if s < S - 1:
                pref[s + 1] = log_add(pref[s], u)
        suff = NEG
        for r in range(S - 1, -1, -1):
            move_v = log_add(pref[r], suff)
            stay_v = guarded_add(lstay[r], src[r], neg_guard)
            dst[r] = log_add(stay_v, move_v)
            suff = log_add(suff, ubuf[r])
        return
    w0 = src[0]
    w1 = src[1]
    l_c = log_add(w0, w1)
    to_f = NEG
    for l in range(S):
        v = src[2 + l]
        ld = ldest[l]
        if v > neg_guard and l_ain > neg_guard and ld > neg_guard:
            to_f = log_add(to_f, (l_ain + ld) + v)
        u = guarded_add3(v, l_bstay, lmove[l], neg_guard)
        ubuf[l] = u
        if l < S - 1:
            pref[l + 1] = log_add(pref[l], u)
    dst[0] = log_add(log_add(guarded_add(c_stay, w0, neg_guard), guarded_add(c_swap, w1, neg_guard)), to_f)
    dst[1] = log_add(log_add(guarded_add(c_swap, w0, neg_guard), guarded_add(c_stay, w1, neg_guard)), to_f)
    exit_c = guarded_add(l_exit, l_c, neg_guard)
    suff = NEG
    for k in range(S - 1, -1, -1):
        r = 2 + k
        move_v = log_add(pref[k], suff)
        stay_v = guarded_add3(src[r], l_bstay, lstay[k], neg_guard)
        dst[r] = log_add(log_add(stay_v, move_v), exit_c)
        suff = log_add(suff, ubuf[k])


@kernel(overloads=_OVERLOADS["step_log_fwd_2d"], cache=True, nogil=True)
def step_log_fwd_2d(src, tmp, dst, pref, S, slot0, slot1, neg_guard):
    """Zero-allocation exact ``O(n0 * n1)`` prefix/suffix log-space forward transition."""
    n0, n1 = src.shape
    k0, cs0, cw0, ai0, ex0, bs0 = slot0.kind, slot0.c_stay, slot0.c_swap, slot0.l_ain, slot0.l_exit, slot0.l_bstay
    ls0, lm0, ld0 = slot0.lstay, slot0.lmove, slot0.ldest
    k1, cs1, cw1, ai1, ex1, bs1 = slot1.kind, slot1.c_stay, slot1.c_swap, slot1.l_ain, slot1.l_exit, slot1.l_bstay
    ls1, lm1, ld1 = slot1.lstay, slot1.lmove, slot1.ldest
    for r1 in range(n1):
        _step_log_fwd_1d(src[:, r1], tmp[:, r1], pref, S, k0, cs0, cw0, ai0, ex0, bs0, ls0, lm0, ld0, neg_guard)
    for s0 in range(n0):
        _step_log_fwd_1d(tmp[s0, :], dst[s0, :], pref, S, k1, cs1, cw1, ai1, ex1, bs1, ls1, lm1, ld1, neg_guard)


@kernel(overloads=_OVERLOADS["step_log_bwd_2d"], cache=True, nogil=True)
def step_log_bwd_2d(src, tmp, dst, pref, ubuf, S, slot0, slot1, neg_guard):
    """Zero-allocation exact ``O(n0 * n1)`` prefix/suffix log-space backward (adjoint) transition."""
    n0, n1 = src.shape
    k0, cs0, cw0, ai0, ex0, bs0 = slot0.kind, slot0.c_stay, slot0.c_swap, slot0.l_ain, slot0.l_exit, slot0.l_bstay
    ls0, lm0, ld0 = slot0.lstay, slot0.lmove, slot0.ldest
    k1, cs1, cw1, ai1, ex1, bs1 = slot1.kind, slot1.c_stay, slot1.c_swap, slot1.l_ain, slot1.l_exit, slot1.l_bstay
    ls1, lm1, ld1 = slot1.lstay, slot1.lmove, slot1.ldest
    for s0 in range(n0):
        _step_log_bwd_1d(src[s0, :], tmp[s0, :], pref, ubuf, S, k1, cs1, cw1, ai1, ex1, bs1, ls1, lm1, ld1, neg_guard)
    for r1 in range(n1):
        _step_log_bwd_1d(tmp[:, r1], dst[:, r1], pref, ubuf, S, k0, cs0, cw0, ai0, ex0, bs0, ls0, lm0, ld0, neg_guard)


@kernel(overloads=_OVERLOADS["_step_log_rates_fwd_1d"], cache=True, inline="always", nogil=True)
def _step_log_rates_fwd_1d(
    src, dst, S, kind, cstay, cmove, l_ain, l_cstay, l_cswap, l_exit, l_nc_stay, l_nc_move, ldest, neg_guard
):
    """Exact ``O(n)`` max-shifted inclusive log-space 1D forward step into ``dst`` (pure log-space safeguard)."""
    if kind == 0:
        m = NEG
        for r in range(S):
            v = src[r]
            if v > m:
                m = v
        if m <= neg_guard:
            for t in range(S):
                dst[t] = NEG
            return
        acc = 0.0
        for r in range(S):
            d = src[r] - m
            if d > -45.0:
                acc += math.exp(d)
        l_all = m + math.log(acc)
        l_base = guarded_add(l_all, cmove, neg_guard)
        for t in range(S):
            dst[t] = _fast_log_add(guarded_add(src[t], cstay, neg_guard), guarded_add(l_base, ldest[t], neg_guard), neg_guard)
        return
    a0, a1 = src[0], src[1]
    l_c = _fast_log_add(a0, a1, neg_guard)
    m_f = NEG
    for r in range(2, S + 2):
        v = src[r]
        if v > m_f:
            m_f = v
    if m_f > neg_guard:
        acc_f = 0.0
        for r in range(2, S + 2):
            d = src[r] - m_f
            if d > -45.0:
                acc_f += math.exp(d)
        l_f = m_f + math.log(acc_f)
    else:
        l_f = NEG
    if l_c <= neg_guard and l_f <= neg_guard:
        for t in range(S + 2):
            dst[t] = NEG
        return
    from_f = guarded_add(l_f, l_exit, neg_guard)
    dst[0] = _fast_log_add(
        _fast_log_add(guarded_add(a0, l_cstay, neg_guard), guarded_add(a1, l_cswap, neg_guard), neg_guard),
        from_f,
        neg_guard,
    )
    dst[1] = _fast_log_add(
        _fast_log_add(guarded_add(a0, l_cswap, neg_guard), guarded_add(a1, l_cstay, neg_guard), neg_guard),
        from_f,
        neg_guard,
    )
    l_m = _fast_log_add(guarded_add(l_ain, l_c, neg_guard), guarded_add(l_nc_move, l_f, neg_guard), neg_guard)
    for l in range(S):
        t = 2 + l
        dst[t] = _fast_log_add(guarded_add(src[t], l_nc_stay, neg_guard), guarded_add(l_m, ldest[l], neg_guard), neg_guard)


@kernel(overloads=_OVERLOADS["_step_log_rates_bwd_1d"], cache=True, inline="always", nogil=True)
def _step_log_rates_bwd_1d(
    src, dst, S, kind, cstay, cmove, l_ain, l_cstay, l_cswap, l_exit, l_nc_stay, l_nc_move, ldest, neg_guard
):
    """Exact ``O(n)`` max-shifted inclusive log-space 1D backward (adjoint) step into ``dst`` (pure log-space safeguard)."""
    if kind == 0:
        m = NEG
        for t in range(S):
            v = src[t]
            lt = ldest[t]
            if v > neg_guard and lt > neg_guard:
                u = lt + v
                if u > m:
                    m = u
        if m > neg_guard:
            acc = 0.0
            for t in range(S):
                v = src[t]
                lt = ldest[t]
                if v > neg_guard and lt > neg_guard:
                    d = (lt + v) - m
                    if d > -45.0:
                        acc += math.exp(d)
            l_pi = m + math.log(acc)
        else:
            l_pi = NEG
        move_v = guarded_add(cmove, l_pi, neg_guard)
        for s in range(S):
            dst[s] = _fast_log_add(guarded_add(cstay, src[s], neg_guard), move_v, neg_guard)
        return
    b0, b1 = src[0], src[1]
    l_c = _fast_log_add(b0, b1, neg_guard)
    m_pi = NEG
    for l in range(S):
        v = src[2 + l]
        lt = ldest[l]
        if v > neg_guard and lt > neg_guard:
            u = lt + v
            if u > m_pi:
                m_pi = u
    if m_pi > neg_guard:
        acc_pi = 0.0
        for l in range(S):
            v = src[2 + l]
            lt = ldest[l]
            if v > neg_guard and lt > neg_guard:
                d = (lt + v) - m_pi
                if d > -45.0:
                    acc_pi += math.exp(d)
        l_pi = m_pi + math.log(acc_pi)
    else:
        l_pi = NEG
    to_f = guarded_add(l_ain, l_pi, neg_guard)
    dst[0] = _fast_log_add(
        _fast_log_add(guarded_add(l_cstay, b0, neg_guard), guarded_add(l_cswap, b1, neg_guard), neg_guard),
        to_f,
        neg_guard,
    )
    dst[1] = _fast_log_add(
        _fast_log_add(guarded_add(l_cswap, b0, neg_guard), guarded_add(l_cstay, b1, neg_guard), neg_guard),
        to_f,
        neg_guard,
    )
    l_m = _fast_log_add(guarded_add(l_exit, l_c, neg_guard), guarded_add(l_nc_move, l_pi, neg_guard), neg_guard)
    for l in range(S):
        s = 2 + l
        dst[s] = _fast_log_add(guarded_add(l_nc_stay, src[s], neg_guard), l_m, neg_guard)


@kernel(overloads=_OVERLOADS["step_log_rates_fwd_2d"], cache=True, nogil=True)
def step_log_rates_fwd_2d(src, tmp, dst, S, slot0, slot1, neg_guard):
    """Exact ``O(n0 * n1)`` 100%-unit-stride max-shifted inclusive log-space forward transition."""
    n0, n1 = src.shape
    k0, cs0, cm0, ai0, lc0, lw0, ex0, ns0, nm0, ld0 = (
        slot0.kind, slot0.cstay, slot0.cmove, slot0.l_ain, slot0.l_cstay,
        slot0.l_cswap, slot0.l_exit, slot0.l_nc_stay, slot0.l_nc_move, slot0.ldest,
    )
    k1, cs1, cm1, ai1, lc1, lw1, ex1, ns1, nm1, ld1 = (
        slot1.kind, slot1.cstay, slot1.cmove, slot1.l_ain, slot1.l_cstay,
        slot1.l_cswap, slot1.l_exit, slot1.l_nc_stay, slot1.l_nc_move, slot1.ldest,
    )
    col_max = np.empty(n1, dtype=np.float64)
    col_sum = np.empty(n1, dtype=np.float64)
    col_base = np.empty(n1, dtype=np.float64)
    # Pass 1: Axis 0 (s0 -> t0), unit-stride along s1
    if k0 == 0:
        for s1 in range(n1):
            col_max[s1] = NEG
            col_sum[s1] = 0.0
        for s0 in range(n0):
            for s1 in range(n1):
                v = src[s0, s1]
                if v > col_max[s1]:
                    col_max[s1] = v
        for s0 in range(n0):
            for s1 in range(n1):
                m1 = col_max[s1]
                if m1 > neg_guard:
                    d = src[s0, s1] - m1
                    if d > -45.0:
                        col_sum[s1] += math.exp(d)
        for s1 in range(n1):
            m1 = col_max[s1]
            if m1 > neg_guard and col_sum[s1] > 0.0:
                col_base[s1] = guarded_add(m1 + math.log(col_sum[s1]), cm0, neg_guard)
            else:
                col_base[s1] = NEG
        for t0 in range(n0):
            lt = ld0[t0]
            for s1 in range(n1):
                if col_max[s1] <= neg_guard:
                    tmp[t0, s1] = NEG
                else:
                    tmp[t0, s1] = _fast_log_add(
                        guarded_add(src[t0, s1], cs0, neg_guard),
                        guarded_add(col_base[s1], lt, neg_guard),
                        neg_guard,
                    )
    else:
        for s1 in range(n1):
            col_max[s1] = NEG
            col_sum[s1] = 0.0
        for s0 in range(2, n0):
            for s1 in range(n1):
                v = src[s0, s1]
                if v > col_max[s1]:
                    col_max[s1] = v
        for s0 in range(2, n0):
            for s1 in range(n1):
                m1 = col_max[s1]
                if m1 > neg_guard:
                    d = src[s0, s1] - m1
                    if d > -45.0:
                        col_sum[s1] += math.exp(d)
        for s1 in range(n1):
            a0 = src[0, s1]
            a1 = src[1, s1]
            l_c = _fast_log_add(a0, a1, neg_guard)
            m1 = col_max[s1]
            l_f = (m1 + math.log(col_sum[s1])) if (m1 > neg_guard and col_sum[s1] > 0.0) else NEG
            if l_c <= neg_guard and l_f <= neg_guard:
                tmp[0, s1] = NEG
                tmp[1, s1] = NEG
                col_base[s1] = NEG
            else:
                from_f = guarded_add(l_f, ex0, neg_guard)
                tmp[0, s1] = _fast_log_add(
                    _fast_log_add(guarded_add(a0, lc0, neg_guard), guarded_add(a1, lw0, neg_guard), neg_guard),
                    from_f,
                    neg_guard,
                )
                tmp[1, s1] = _fast_log_add(
                    _fast_log_add(guarded_add(a0, lw0, neg_guard), guarded_add(a1, lc0, neg_guard), neg_guard),
                    from_f,
                    neg_guard,
                )
                col_base[s1] = _fast_log_add(
                    guarded_add(ai0, l_c, neg_guard), guarded_add(nm0, l_f, neg_guard), neg_guard
                )
        for l in range(S):
            t0 = 2 + l
            lt = ld0[l]
            for s1 in range(n1):
                tmp[t0, s1] = _fast_log_add(
                    guarded_add(src[t0, s1], ns0, neg_guard),
                    guarded_add(col_base[s1], lt, neg_guard),
                    neg_guard,
                )
    # Pass 2: Axis 1 (s1 -> t1), unit-stride along t1
    for t0 in range(n0):
        _step_log_rates_fwd_1d(tmp[t0, :], dst[t0, :], S, k1, cs1, cm1, ai1, lc1, lw1, ex1, ns1, nm1, ld1, neg_guard)


@kernel(overloads=_OVERLOADS["step_log_rates_bwd_2d"], cache=True, nogil=True)
def step_log_rates_bwd_2d(src, tmp, dst, S, slot0, slot1, neg_guard):
    """Exact ``O(n0 * n1)`` 100%-unit-stride max-shifted inclusive log-space backward (adjoint) transition."""
    n0, n1 = src.shape
    k0, cs0, cm0, ai0, lc0, lw0, ex0, ns0, nm0, ld0 = (
        slot0.kind, slot0.cstay, slot0.cmove, slot0.l_ain, slot0.l_cstay,
        slot0.l_cswap, slot0.l_exit, slot0.l_nc_stay, slot0.l_nc_move, slot0.ldest,
    )
    k1, cs1, cm1, ai1, lc1, lw1, ex1, ns1, nm1, ld1 = (
        slot1.kind, slot1.cstay, slot1.cmove, slot1.l_ain, slot1.l_cstay,
        slot1.l_cswap, slot1.l_exit, slot1.l_nc_stay, slot1.l_nc_move, slot1.ldest,
    )
    # Pass 1: Axis 1 adjoint (t1 -> s1), unit-stride along s1
    for t0 in range(n0):
        _step_log_rates_bwd_1d(src[t0, :], tmp[t0, :], S, k1, cs1, cm1, ai1, lc1, lw1, ex1, ns1, nm1, ld1, neg_guard)
    # Pass 2: Axis 0 adjoint (t0 -> s0), unit-stride along s1
    col_max = np.empty(n1, dtype=np.float64)
    col_sum = np.empty(n1, dtype=np.float64)
    col_base = np.empty(n1, dtype=np.float64)
    if k0 == 0:
        for s1 in range(n1):
            col_max[s1] = NEG
            col_sum[s1] = 0.0
        for t0 in range(n0):
            lt = ld0[t0]
            if lt > neg_guard:
                for s1 in range(n1):
                    v = tmp[t0, s1]
                    if v > neg_guard:
                        u = lt + v
                        if u > col_max[s1]:
                            col_max[s1] = u
        for t0 in range(n0):
            lt = ld0[t0]
            if lt > neg_guard:
                for s1 in range(n1):
                    m1 = col_max[s1]
                    v = tmp[t0, s1]
                    if m1 > neg_guard and v > neg_guard:
                        d = (lt + v) - m1
                        if d > -45.0:
                            col_sum[s1] += math.exp(d)
        for s1 in range(n1):
            m1 = col_max[s1]
            l_pi = (m1 + math.log(col_sum[s1])) if (m1 > neg_guard and col_sum[s1] > 0.0) else NEG
            col_base[s1] = guarded_add(cm0, l_pi, neg_guard)
        for s0 in range(n0):
            for s1 in range(n1):
                dst[s0, s1] = _fast_log_add(guarded_add(cs0, tmp[s0, s1], neg_guard), col_base[s1], neg_guard)
    else:
        for s1 in range(n1):
            col_max[s1] = NEG
            col_sum[s1] = 0.0
        for l in range(S):
            lt = ld0[l]
            if lt > neg_guard:
                t0 = 2 + l
                for s1 in range(n1):
                    v = tmp[t0, s1]
                    if v > neg_guard:
                        u = lt + v
                        if u > col_max[s1]:
                            col_max[s1] = u
        for l in range(S):
            lt = ld0[l]
            if lt > neg_guard:
                t0 = 2 + l
                for s1 in range(n1):
                    m1 = col_max[s1]
                    v = tmp[t0, s1]
                    if m1 > neg_guard and v > neg_guard:
                        d = (lt + v) - m1
                        if d > -45.0:
                            col_sum[s1] += math.exp(d)
        for s1 in range(n1):
            b0 = tmp[0, s1]
            b1 = tmp[1, s1]
            l_c = _fast_log_add(b0, b1, neg_guard)
            m1 = col_max[s1]
            l_pi = (m1 + math.log(col_sum[s1])) if (m1 > neg_guard and col_sum[s1] > 0.0) else NEG
            to_f = guarded_add(ai0, l_pi, neg_guard)
            dst[0, s1] = _fast_log_add(
                _fast_log_add(guarded_add(lc0, b0, neg_guard), guarded_add(lw0, b1, neg_guard), neg_guard),
                to_f,
                neg_guard,
            )
            dst[1, s1] = _fast_log_add(
                _fast_log_add(guarded_add(lw0, b0, neg_guard), guarded_add(lc0, b1, neg_guard), neg_guard),
                to_f,
                neg_guard,
            )
            col_base[s1] = _fast_log_add(
                guarded_add(ex0, l_c, neg_guard), guarded_add(nm0, l_pi, neg_guard), neg_guard
            )
        for s0 in range(2, n0):
            for s1 in range(n1):
                dst[s0, s1] = _fast_log_add(guarded_add(ns0, tmp[s0, s1], neg_guard), col_base[s1], neg_guard)


__all__ = [
    "LOG_HALF",
    "NEG",
    "ONE_MINUS_EPS",
    "LinSlot",
    "LogRateSlot",
    "LogSlot",
    "failure_edge_params",
    "guarded_add",
    "guarded_add3",
    "is_identity_gauge",
    "lin_slot_from_packed",
    "log_rate_slots",
    "log_slot_from_packed",
    "mix_gauge_log_pair",
    "namedtuple_type",
    "step_lin_bwd_2d",
    "step_lin_fwd_2d",
    "step_lin_rates_bwd_2d",
    "step_lin_rates_fwd_2d",
    "step_log_bwd_2d",
    "step_log_fwd_2d",
    "step_log_rates_bwd_2d",
    "step_log_rates_fwd_2d",
]
