"""The local selection objective: fitted log likelihood plus a coding regularizer.

Owns LS03/LS04; no environment, storage, clocks or diagnostics side effects.
Method: docs/methods/selection.md#ls03.
Selection.objective.description prefers the largest matching within its relative band;
matching relaxations are strict and canonical matching order is a stated rule, never reversed.

regularizer(panel, f) = -description - log K - log(K + 1) + (1/K) sum_a log(K f_a)
The description codes a free row as a new haplotype drawn from the cohort (its alleles under the block's cohort
ALT frequencies, the law of the unexplained copy: science.shared.misfit), n free rows as an unordered set
(-log n!); rows claimed by the assembled context's founders are coded by reference to their founder plus their
edits (``ContextFounders``). The frequency term is the log density of a Dirichlet(1 + 1/K) prior on the copy
frequencies (up to its normaliser, zero at uniform frequencies), whose MAP is the frequency M-step's one extra count
spread uniformly (fit.py). With the K prior and the cohort-law code this is the marginal-likelihood criterion of
discovery's panel score (science.discovery.marginal) at the MAP frequencies; the known-truth check of release 4.31
(lab431, E2) found that the frequency term, with or without a Laplace factor for integrating the frequencies, does
not change the chosen count.
"""

from __future__ import annotations

import functools
from hashlib import blake2b
import math

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

from ...contracts.selection import PathFit
from ...core.kernels import kernel
from ..shared.misfit import row_code, set_code
from .parameters import DESCRIPTION_MEMO_ENTRIES, DESCRIPTION_TIE, MATCHING_SLACK

__all__ = [
    "ContextFounders",
    "ContextScreen",
    "coded_regularizer",
    "edit_ball_code",
    "matching_costs",
    "regularizer",
    "selection_objective",
]


def regularizer(
    panel: NDArray[np.int64],
    frequencies: NDArray[np.float64],
    description: float | None = None,
    *,
    site_frequency: NDArray[np.float64] | None = None,
) -> float:
    """Return the fixed-K founder prior and description penalty in nats.

    ``panel`` is a distinct binary int64[K, L] dictionary with K > 0;
    ``frequencies`` is a positive normalized float64[K] vector in the same row
    order. ``description`` is the panel's description in nats: None = every row is a new row, the code of the
    unordered set of rows under the cohort law (science.shared.misfit.set_code at ``site_frequency`` float64[L], the
    block's cohort ALT frequencies; None = 1/2 at every site); otherwise a context description from ContextFounders
    or ContextScreen (the free rows' codes and the claimed rows' edit codes). The returned log-prior includes the K
    prior and the frequencies' Dirichlet(1 + 1/K) prior density. Inputs are neither normalized nor mutated here.
    """
    k, length = panel.shape
    if description is None:
        description = set_code(panel, _site_frequency(site_frequency, length))
    value = -float(description) - math.log(k) - math.log(k + 1)
    # The Dirichlet(1 + 1/K) prior density of the frequencies (zero at uniform); its MAP extra counts total one.
    value += float(np.log(k * frequencies).sum() / k)
    return value


def _site_frequency(site_frequency, length: int) -> NDArray[np.float64]:
    """The block's cohort ALT frequencies, or 1/2 at every site when none is given."""
    if site_frequency is None:
        return np.full(int(length), 0.5)
    frequency = np.asarray(site_frequency, dtype=np.float64)
    if not np.all((frequency > 0.0) & (frequency < 1.0)):
        # a row code is then infinite and the transformed matching undefined; the cohort law is smoothed, so a
        # stage never passes an endpoint (science.shared.cohort)
        raise ValueError("site frequencies of the description must lie strictly between 0 and 1")
    return frequency


def _row_ceiling(frequency: NDArray[np.float64]) -> float:
    """The largest code a row of the block can have: the rarer allele at every site (nats)."""
    return float(-np.minimum(np.log(frequency), np.log1p(-frequency)).sum())


def _free_dictionary(rows: int, ceiling: float) -> NDArray[np.float64]:
    """dictionary[n], n = 0..rows free rows of a ``rows``-row panel, in the units of the transformed claim costs
    (edit code - the row's own code + ceiling): choosing n free rows of ``rows`` adds -log n! and returns the
    ceiling of each of the rows - n claimed ones. The panel's description is then the sum of its rows' codes plus
    the transformed claim costs plus this term."""
    n = np.arange(rows + 1, dtype=np.float64)
    return np.asarray([-math.lgamma(value + 1.0) for value in n]) - (rows - n) * float(ceiling)


_DISTANCE_MEMO_ENTRIES = DESCRIPTION_MEMO_ENTRIES * 8


def _int_array_digest(array: NDArray[np.int64]) -> bytes:
    """Compact 32-byte BLAKE2b digest of a contiguous integer array (uses int8 when in range, tagged)."""
    if array.size == 0:
        return b""
    if int(array.min()) >= -128 and int(array.max()) <= 127:
        buf = np.ascontiguousarray(array, dtype=np.int8)
        return blake2b(buf.view(np.uint8), digest_size=32, person=b"sel_i8").digest()
    buf = np.ascontiguousarray(array, dtype=np.int64)
    return blake2b(buf.view(np.uint8), digest_size=32, person=b"sel_i64").digest()


@kernel(overloads="f64[2], i64, f64", cache=True, nogil=True)
def _partial_sinkhorn_newton_kernel(a_mat, max_iterations, tol):
    """Compiled reduced damped Newton solver for strictly convex partial-Sinkhorn dual (R >= C)."""
    r_dim, k_dim = a_mat.shape
    v = np.empty(k_dim, dtype=np.float64)
    v_lo = np.empty(k_dim, dtype=np.float64)
    for j in range(k_dim):
        col_max = 0.0
        for i in range(r_dim):
            val = a_mat[i, j]
            if np.isfinite(val) and val > col_max:
                col_max = val
        v[j] = -0.5 * col_max
        # Exact lower bound v_min[j] = -log(1 + sum_i exp(A_ij)) <= v_j* <= 0 (with tiny cushion for interiority).
        s_exp = math.exp(-col_max) if col_max < 60.0 else 0.0
        for i in range(r_dim):
            val = a_mat[i, j]
            if np.isfinite(val):
                diff = val - col_max
                if diff > -60.0:
                    s_exp += math.exp(diff)
        v_lo[j] = -(col_max + math.log(s_exp)) - 1e-6

    lse = np.empty(r_dim, dtype=np.float64)
    p_mat = np.empty((r_dim, k_dim), dtype=np.float64)
    p0 = np.empty(r_dim, dtype=np.float64)
    t_vec = np.empty(k_dim, dtype=np.float64)

    lse_new = np.empty(r_dim, dtype=np.float64)
    p_new = np.empty((r_dim, k_dim), dtype=np.float64)
    p0_new = np.empty(r_dim, dtype=np.float64)
    t_new = np.empty(k_dim, dtype=np.float64)

    c_vec = np.empty(k_dim, dtype=np.float64)
    grad = np.empty(k_dim, dtype=np.float64)
    hess = np.empty((k_dim, k_dim), dtype=np.float64)
    chol = np.empty((k_dim, k_dim), dtype=np.float64)
    step = np.empty(k_dim, dtype=np.float64)
    d_vec = np.empty(k_dim, dtype=np.float64)
    v_new = np.empty(k_dim, dtype=np.float64)
    expm1_d = np.empty(k_dim, dtype=np.float64)
    nz_cols = np.empty(k_dim, dtype=np.int64)

    # Initial evaluation at v.
    for j in range(k_dim):
        vj = v[j]
        t_vec[j] = math.exp(vj) if vj > -60.0 else 0.0
    for i in range(r_dim):
        rm = 0.0
        for j in range(k_dim):
            val = a_mat[i, j]
            if np.isfinite(val):
                m = val + v[j]
                if m > rm:
                    rm = m
        e0 = math.exp(-rm) if rm < 60.0 else 0.0
        denom = e0
        for j in range(k_dim):
            val = a_mat[i, j]
            if np.isfinite(val):
                diff = val + v[j] - rm
                if diff > -60.0:
                    em = math.exp(diff)
                    p_mat[i, j] = em
                    denom += em
                else:
                    p_mat[i, j] = 0.0
            else:
                p_mat[i, j] = 0.0
        inv_d = 1.0 / denom
        lse[i] = rm + math.log(denom)
        p0[i] = e0 * inv_d
        for j in range(k_dim):
            if p_mat[i, j] > 0.0:
                p_mat[i, j] *= inv_d

    n_iters = max_iterations if max_iterations > 1 else 1
    for _ in range(n_iters):
        for j in range(k_dim):
            c_vec[j] = 0.0
        for i in range(r_dim):
            for j in range(k_dim):
                pij = p_mat[i, j]
                if pij > 0.0:
                    c_vec[j] += pij
        max_g = 0.0
        for j in range(k_dim):
            g = c_vec[j] + t_vec[j] - 1.0
            grad[j] = g
            ag = abs(g)
            if ag > max_g:
                max_g = ag
        if max_g < tol:
            break

        # Row-oriented sparse-nz cancellation-free SPD Hessian (skips all zeros & subnormals).
        for j in range(k_dim):
            for k in range(k_dim):
                hess[j, k] = 0.0
            hess[j, j] = t_vec[j]
        has_offdiag = False
        for i in range(r_dim):
            nnz = 0
            p0i = p0[i]
            for j in range(k_dim):
                pij = p_mat[i, j]
                if pij > 1e-16:
                    nz_cols[nnz] = j
                    nnz += 1
                    if p0i > 0.0:
                        hess[j, j] += pij * p0i
            if nnz > 1:
                has_offdiag = True
            for a_idx in range(nnz):
                ja = nz_cols[a_idx]
                pa = p_mat[i, ja]
                for b_idx in range(a_idx + 1, nnz):
                    jb = nz_cols[b_idx]
                    prod = pa * p_mat[i, jb]
                    hess[ja, jb] -= prod
                    hess[jb, ja] -= prod
                    hess[ja, ja] += prod
                    hess[jb, jb] += prod

        # Exact diagonal fast-path or Cholesky factorization with escalating Levenberg ridge (no heap allocations).
        solved = False
        if not has_offdiag:
            ok = True
            for j in range(k_dim):
                hjj = hess[j, j] + 1e-12
                if not (hjj > 0.0) or not np.isfinite(hjj):
                    ok = False
                    break
                step[j] = -grad[j] / hjj
            solved = ok
        if not solved:
            ridge = 1e-12
            for _attempt in range(10):
                ok = True
                for j in range(k_dim):
                    for k in range(j):
                        s = hess[j, k]
                        for m in range(k):
                            cjm = chol[j, m]
                            if cjm != 0.0:
                                s -= cjm * chol[k, m]
                        chol[j, k] = s / chol[k, k] if s != 0.0 else 0.0
                    s = hess[j, j] + ridge
                    for m in range(j):
                        cjm = chol[j, m]
                        if cjm != 0.0:
                            s -= cjm * cjm
                    if not (s > 0.0) or not np.isfinite(s):
                        ok = False
                        break
                    chol[j, j] = math.sqrt(s)
                if ok:
                    for j in range(k_dim):
                        s = -grad[j]
                        for m in range(j):
                            cjm = chol[j, m]
                            if cjm != 0.0:
                                s -= cjm * step[m]
                        step[j] = s / chol[j, j]
                    for j in range(k_dim - 1, -1, -1):
                        s = step[j]
                        for m in range(j + 1, k_dim):
                            cmj = chol[m, j]
                            if cmj != 0.0:
                                s -= cmj * step[m]
                        step[j] = s / chol[j, j]
                    solved = True
                    break
                ridge *= 100.0

        if not solved:
            for j in range(k_dim):
                step[j] = -grad[j]

        # Project Newton target onto exact box [v_lo, 0.0] so singular flat directions jump directly to 0.
        slope = 0.0
        for j in range(k_dim):
            target = v[j] + step[j]
            if target > 0.0:
                target = 0.0
            elif target < v_lo[j]:
                target = v_lo[j]
            dj = target - v[j]
            d_vec[j] = dj
            slope += grad[j] * dj

        if not (slope < 0.0) or not np.isfinite(slope):
            raw_slope = 0.0
            for j in range(k_dim):
                raw_slope += grad[j] * step[j]
            if raw_slope < 0.0 and np.isfinite(raw_slope):
                s_max = 1.0
                for j in range(k_dim):
                    sj = step[j]
                    if sj > 0.0 and v[j] + s_max * sj > 0.0:
                        cand = -v[j] / sj
                        if cand < s_max:
                            s_max = cand
                    elif sj < 0.0 and v[j] + s_max * sj < v_lo[j]:
                        cand = (v_lo[j] - v[j]) / sj
                        if cand < s_max:
                            s_max = cand
                if s_max > 1e-8:
                    slope = 0.0
                    for j in range(k_dim):
                        dj = s_max * step[j]
                        d_vec[j] = dj
                        slope += grad[j] * dj
                else:
                    slope = 0.0
                    for j in range(k_dim):
                        target = v[j] - grad[j]
                        if target > 0.0:
                            target = 0.0
                        elif target < v_lo[j]:
                            target = v_lo[j]
                        dj = target - v[j]
                        d_vec[j] = dj
                        slope += grad[j] * dj
            else:
                slope = 0.0
                for j in range(k_dim):
                    target = v[j] - grad[j]
                    if target > 0.0:
                        target = 0.0
                    elif target < v_lo[j]:
                        target = v_lo[j]
                    dj = target - v[j]
                    d_vec[j] = dj
                    slope += grad[j] * dj
        if not (slope < 0.0):
            break

        max_d = 0.0
        sum_d = 0.0
        for j in range(k_dim):
            sum_d += d_vec[j]
            ad = abs(d_vec[j])
            if ad > max_d:
                max_d = ad

        alpha = 1.0
        accepted = False
        for _bt in range(40):
            for j in range(k_dim):
                v_new[j] = v[j] + alpha * d_vec[j]
            if alpha * max_d <= 0.5:
                # Cancellation-free Bregman form: df = g^T delta + sum_i (log1p(x_i) - x_i) + sum_j (c_j + t_j)(expm1(dj) - dj).
                df = alpha * slope
                for j in range(k_dim):
                    dj = alpha * d_vec[j]
                    ed = math.expm1(dj)
                    expm1_d[j] = ed
                    if abs(dj) < 1e-4:
                        quad = 0.5 * dj * dj * (1.0 + dj / 3.0 + dj * dj / 12.0)
                    else:
                        quad = ed - dj
                    df += (c_vec[j] + t_vec[j]) * quad
                for i in range(r_dim):
                    xi = 0.0
                    for j in range(k_dim):
                        pij = p_mat[i, j]
                        if pij > 0.0:
                            xi += pij * expm1_d[j]
                    if abs(xi) < 1e-4:
                        df += -0.5 * xi * xi * (1.0 - (2.0 / 3.0) * xi + 0.5 * xi * xi)
                    else:
                        df += math.log1p(xi) - xi
                if np.isfinite(df) and df <= 1e-4 * alpha * slope:
                    for j in range(k_dim):
                        vn = v_new[j]
                        v[j] = vn
                        t_vec[j] = math.exp(vn) if vn > -60.0 else 0.0
                    for i in range(r_dim):
                        rm = 0.0
                        for j in range(k_dim):
                            val = a_mat[i, j]
                            if np.isfinite(val):
                                m = val + v[j]
                                if m > rm:
                                    rm = m
                        e0 = math.exp(-rm) if rm < 60.0 else 0.0
                        denom = e0
                        for j in range(k_dim):
                            val = a_mat[i, j]
                            if np.isfinite(val):
                                diff = val + v[j] - rm
                                if diff > -60.0:
                                    em = math.exp(diff)
                                    p_mat[i, j] = em
                                    denom += em
                                else:
                                    p_mat[i, j] = 0.0
                            else:
                                p_mat[i, j] = 0.0
                        inv_d = 1.0 / denom
                        lse[i] = rm + math.log(denom)
                        p0[i] = e0 * inv_d
                        for j in range(k_dim):
                            if p_mat[i, j] > 0.0:
                                p_mat[i, j] *= inv_d
                    accepted = True
                    break
            else:
                df = -alpha * sum_d
                for j in range(k_dim):
                    vn = v_new[j]
                    tn = math.exp(vn) if vn > -60.0 else 0.0
                    t_new[j] = tn
                    df += tn - t_vec[j]
                for i in range(r_dim):
                    rm = 0.0
                    for j in range(k_dim):
                        val = a_mat[i, j]
                        if np.isfinite(val):
                            m = val + v_new[j]
                            if m > rm:
                                rm = m
                    e0 = math.exp(-rm) if rm < 60.0 else 0.0
                    denom = e0
                    for j in range(k_dim):
                        val = a_mat[i, j]
                        if np.isfinite(val):
                            diff = val + v_new[j] - rm
                            if diff > -60.0:
                                em = math.exp(diff)
                                p_new[i, j] = em
                                denom += em
                            else:
                                p_new[i, j] = 0.0
                        else:
                            p_new[i, j] = 0.0
                    inv_d = 1.0 / denom
                    ln = rm + math.log(denom)
                    lse_new[i] = ln
                    p0_new[i] = e0 * inv_d
                    df += ln - lse[i]
                    for j in range(k_dim):
                        if p_new[i, j] > 0.0:
                            p_new[i, j] *= inv_d
                if np.isfinite(df) and df <= 1e-4 * alpha * slope:
                    for j in range(k_dim):
                        v[j] = v_new[j]
                        t_vec[j] = t_new[j]
                    for i in range(r_dim):
                        lse[i] = lse_new[i]
                        p0[i] = p0_new[i]
                        for j in range(k_dim):
                            p_mat[i, j] = p_new[i, j]
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            break
    return p_mat


def _partial_sinkhorn_newton(
    log_k: NDArray[np.float64],
    *,
    max_iterations: int = 128,
    tol: float = 1e-12,
) -> NDArray[np.float64]:
    """Solve the strictly convex partial-Sinkhorn dual for ``log_k: float64[F, K]`` via reduced damped Newton.

    Eliminates the larger side analytically via ``u_i*(v) = -log(1 + sum_j exp(A_ij + v_j))`` so row
    residuals vanish identically at every step and the Schur-complement Hessian
    ``H(v) = diag(c + exp(v)) - P.T @ P`` is SPD of size ``min(F, K) x min(F, K)`` (<= 30 x 30).
    Uses overflow-safe logsumexp evaluation, box projection onto ``[v_min, 0]``, cancellation-free
    diagonal Hessian and Bregman Armijo backtracking so ``L = 100..2000+`` blocks converge cleanly.
    """
    log_k = np.asarray(log_k, dtype=np.float64)
    f_count, k_count = log_k.shape
    if f_count == 0 or k_count == 0:
        return np.zeros((f_count, k_count), dtype=np.float64)
    if not np.any(np.isfinite(log_k)):
        return np.zeros((f_count, k_count), dtype=np.float64)
    transposed = f_count < k_count
    a_mat = np.ascontiguousarray(log_k.T if transposed else log_k, dtype=np.float64)
    p_mat = _partial_sinkhorn_newton_kernel(a_mat, int(max_iterations), float(tol))
    out = p_mat.T if transposed else p_mat
    return np.ascontiguousarray(out, dtype=np.float64)


class ContextFounders:
    """The assembled context's founders in one block, for the dictionary code.

    ``founders`` holds local rows of the covering component's assembled founders (-1 = no call).
    Each founder with at least one called site retains one claim, even when
    several founders have the same local calls. Their shared member list
    pools witnesses without changing the number of claims. Uncalled entries
    are normalised to -1.

    Any founder may claim any panel row; a claimed row is coded by reference to its founder plus its
    edits, log V(n_f, d) with V(n, d) = sum_{j<=d} C(n, j) for d differing sites among the founder's
    n_f called sites (0 for an exact copy, increasing in d, at most n_f log 2). Rows no founder claims
    are coded as new rows (the dictionary term). The panel's code is its shortest description: the
    number of claimed rows m and the matching minimise the summed edit codes plus the free rows'
    dictionary term (``_best_assignment``), so the code is a function of the row set, and for fixed
    distinct claimers and called masks one changed call moves it by at most one edit increment, never
    by a whole free row. The code covers only called sites: a claimed row's alleles at its founder's
    uncalled sites carry no code (a context-reuse penalty, not a complete code). Distances are cached
    per distinct row.

    """

    def __init__(
        self, founders: NDArray[np.int64], *, reverse: bool = False, site_frequency: NDArray[np.float64] | None = None
    ) -> None:
        founders = np.asarray(founders, dtype=np.int64)
        # A free row is a new haplotype drawn from the cohort (science.shared.misfit.row_code at the block's cohort ALT
        # frequencies; None = 1/2 at every site). A founder claims a row when its edit code is below the row's own code:
        # the matching runs on the non-negative transformed costs edit - row code + ceiling.
        self.site_frequency = _site_frequency(site_frequency, founders.shape[1])
        self.ceiling = _row_ceiling(self.site_frequency)
        called = founders >= 0
        informative = called.any(axis=1)
        # Retain founder multiplicity (D04-28): every informative input row remains a claimer so two
        # distinct assembled founders becoming locally identical do not collapse 2 -> 1 and trigger a
        # tens-of-nats free-row cliff. Identical (called alleles, called mask) rows share their full
        # input-index group in ``self.members`` so witness masks union symmetrically across equal rows.
        inf_idx = np.flatnonzero(informative)
        groups: dict[tuple[bytes, bytes], list[int]] = {}
        row_keys: list[tuple[bytes, bytes]] = []
        for index in inf_idx:
            masked = np.where(called[index], founders[index], -1)
            key = (masked.tobytes(), called[index].tobytes())
            row_keys.append(key)
            groups.setdefault(key, []).append(int(index))
        group_arrays = {key: np.asarray(indices, dtype=np.int64) for key, indices in groups.items()}
        for arr in group_arrays.values():
            arr.flags.writeable = False
        members = tuple(group_arrays[key] for key in row_keys)
        source = np.ascontiguousarray(inf_idx, dtype=np.int64)
        self.called = np.ascontiguousarray(called[source])
        self.founders = np.ascontiguousarray(np.where(self.called, founders[source], -1), dtype=np.int64)
        # Input-row index and full identical-template input-index group per informative claimer.
        self.source = source
        self.members = members
        self.n_called = self.called.sum(axis=1)
        for array in (self.founders, self.called, self.source, self.n_called):
            array.flags.writeable = False
        self._distances: dict[bytes, np.ndarray] = {}
        # A panel's description is independent of frequencies and is reused by fits and snaps.
        # Keys store (shape, 32-byte BLAKE2b digest) instead of int64 panel.tobytes() (AUDIT-04:191).
        self._descriptions: dict[tuple[int, int, bytes], tuple[np.ndarray, int, float]] = {}

    def __len__(self) -> int:
        return len(self.founders)

    def _columns(self, panel):
        columns = []
        for row in np.asarray(panel, dtype=np.int64):
            key = _int_array_digest(row)
            value = self._distances.get(key)
            if value is None:
                if len(self._distances) >= _DISTANCE_MEMO_ENTRIES:
                    self._distances.clear()
                value = self._distances[key] = ((self.founders != row[None, :]) & self.called).sum(axis=1)
            columns.append(value)
        return np.stack(columns, axis=1)

    def claims(self, panel: NDArray[np.int64]) -> tuple[NDArray[np.bool_], int, float]:
        """(claimed mask, free-row count, the panel's whole description in nats: the free rows' codes under the cohort
        law minus log(free!), plus the claimed rows' edit codes)."""
        k, length = np.shape(panel)
        claimed = np.zeros(k, dtype=bool)
        if not len(self.founders):
            return claimed, k, set_code(np.asarray(panel, dtype=np.int64), self.site_frequency)
        panel = np.ascontiguousarray(panel, dtype=np.int64)
        key = (int(k), int(length), _int_array_digest(panel))
        known = self._descriptions.get(key)
        if known is None:
            if len(self._descriptions) >= DESCRIPTION_MEMO_ENTRIES:
                self._descriptions.clear()
            known = self._descriptions[key] = self._best_assignment(
                self._columns(panel), k, length, row_code(panel, self.site_frequency)
            )
        return known[0].copy(), known[1], known[2]

    def _cost_matrix(self, distance, row_codes, n_called=None) -> NDArray[np.float64]:
        f_count = len(self.founders)
        k = distance.shape[1]
        n_called = self.n_called if n_called is None else n_called
        row_codes = np.asarray(row_codes, dtype=np.float64)
        cost = np.empty((f_count, k), dtype=np.float64)
        for f in range(f_count):
            cost[f] = _edit_codes(int(n_called[f]))[np.asarray(distance[f], dtype=np.int64)]
        cost += (self.ceiling - row_codes)[None, :]  # a claim replaces the row's own code by the founder's edit code
        return cost

    def soft_claimer_weights(
        self,
        panel: NDArray[np.int64],
        *,
        temperature: float = 0.5,
        max_iterations: int = 128,
    ) -> NDArray[np.float64]:
        """``float64[F, K]``: entropic partial-Sinkhorn soft matching probabilities between context founders
        and panel rows (D04-53 / M1a).

        Solves the unique strictly-convex log-domain partial-matching fixed point
        ``u_f * (1 + sum_r K_fr * v_r) = 1``, ``v_r * (1 + sum_f u_f * K_fr) = 1`` with
        ``K_fr = exp(-(edit_code[f, r] - row_code[r]) / temperature)`` and ``P_fr = u_f * K_fr * v_r``
        by minimizing the reduced strictly convex dual
        ``phi(v) = sum_i log(1 + sum_j exp(log_K[i, j] + v_j)) + sum_j exp(v_j) - sum_j v_j``
        via overflow-safe damped Newton with Cholesky solve and Armijo backtracking
        (O(min(F, K)^3) per step, converging to < 1e-12 residual even at L = 800+).
        Properties: ``sum_r P_fr < 1`` and ``sum_f P_fr < 1``, C^infty smooth in all costs with zero
        ``1e-9`` slack cliff, exact zero-temperature limit matching optimal partial bipartite matchings
        (splitting ties equally), and strictly invariant under founder order, row order, 0/1 REF/ALT
        swap, and chromosome mirror.
        """
        panel = np.asarray(panel, dtype=np.int64)
        f_count = len(self.founders)
        k = int(panel.shape[0])
        if f_count == 0 or k == 0:
            return np.zeros((f_count, k), dtype=np.float64)
        distance = self._columns(panel)
        codes = row_code(panel, self.site_frequency)
        edit = np.empty((f_count, k), dtype=np.float64)
        for f in range(f_count):
            edit[f] = _edit_codes(int(self.n_called[f]))[np.asarray(distance[f], dtype=np.int64)]
        # Net claim cost change (negative = founder f explains row r cheaper than coding r free).
        delta = edit - codes[None, :]
        tau = max(float(temperature), 1e-6)
        log_k = -delta / tau
        return _partial_sinkhorn_newton(log_k, max_iterations=int(max_iterations))

    def optimal_claimers(self, panel: NDArray[np.int64]) -> tuple[NDArray[np.bool_], tuple[tuple[int, ...], ...]]:
        """``(always_claimed bool[K], claimers tuple[tuple[int, ...], ...])`` across all equal-cost shortest-description
        matchings of ``panel`` (A37-12).

        Invariant to 0/1 REF/ALT swap, chromosome mirror, founder order, and panel row order: ``always_claimed[r]`` is
        True iff every optimal size-``m`` matching claims row ``r``; ``claimers[r]`` holds every founder ``f`` claiming
        ``r`` in at least one optimal size-``m`` matching."""
        panel = np.asarray(panel, dtype=np.int64)
        k, _length = panel.shape
        if not len(self.founders) or k == 0:
            return np.zeros(k, dtype=np.bool_), tuple(() for _ in range(k))
        distance = self._columns(panel)
        codes = row_code(panel, self.site_frequency)
        cost = self._cost_matrix(distance, codes)
        sizes = matching_costs(cost)
        free, _ = _shortest_description(
            [code for code, _ in sizes], k, self.ceiling, float(math.fsum(codes.tolist()))
        )
        m = k - free
        opt_total, assignment = sizes[m]
        return _optimal_matching_support(cost, assignment, opt_total)

    def matched(self, panel: NDArray[np.int64]) -> list[tuple[int, int]]:
        """All ``(founder, row)`` pairs belonging to any equal-cost shortest-description matching of ``panel``.

        Eliminates lexicographic byte tie-breaking (A37-12) so matched pairs are strictly invariant to founder order,
        row order, 0/1 REF/ALT swap, and chromosome mirror."""
        _, claimers = self.optimal_claimers(panel)
        return sorted((f, r) for r, founders in enumerate(claimers) for f in founders)

    def _best_assignment(self, distance, k, length, row_codes):
        return self._description(distance, k, length, row_codes)[:3]

    def _description(self, distance, k, length, row_codes, n_called=None):
        """(claimed mask, free-row count, edit code) of the panel's shortest description:
        any unique founder claimer may claim any row at the monotone edit-ball code of their distance, and
        the number of claimed rows m is chosen to minimise the summed edit codes plus the free rows'
        dictionary term. Minimum edit costs of every matching size come from one successive-shortest-augmenting-path
        pass (O(min(F, K) (F + K)^2))."""
        row_codes = np.asarray(row_codes, dtype=np.float64)
        cost = self._cost_matrix(distance, row_codes, n_called)
        sizes = matching_costs(cost)
        free, description = _shortest_description(
            [code for code, _ in sizes], k, self.ceiling, float(math.fsum(row_codes.tolist()))
        )
        m = k - free
        _, assignment = sizes[m]
        claimed = np.zeros(k, dtype=bool)
        claimed[[r for r in assignment if r >= 0]] = True
        return claimed, k - m, float(description), assignment

    def free(self, panel: NDArray[np.int64]) -> int:
        return self.claims(panel)[1]


@functools.lru_cache(maxsize=512)
def _edit_codes(n: int) -> NDArray[np.float64]:
    """edit_ball_code(n, d) for d = 0..n (a founder's distance to a row never exceeds its called sites), read-only.

    Computed in O(n) via ``np.logaddexp.accumulate`` on log binomial coefficients, avoiding O(n^2) summation per call
    and unbounded cache growth across distinct ``n``."""
    n = int(n)
    if n <= 0:
        codes = np.zeros(1, dtype=np.float64)
        codes.flags.writeable = False
        return codes
    j = np.arange(n + 1, dtype=np.float64)
    log_comb = gammaln(n + 1.0) - gammaln(j + 1.0) - gammaln(n - j + 1.0)
    full = n * math.log(2.0)
    codes = np.minimum(np.logaddexp.accumulate(log_comb), full)
    codes[0] = 0.0
    codes[n] = full
    codes.flags.writeable = False
    return codes


def edit_ball_code(n: int, d: int) -> float:
    """log sum_{j<=d} C(n, j) (nats): the code length of a row within Hamming distance d of a founder's n called sites.
    Increasing in d (unlike log C(n, d), which falls again beyond n/2); 0 at d = 0."""
    if d <= 0 or n <= 0:
        return 0.0
    if d >= n:
        return n * math.log(2.0)  # the whole space: the exact endpoint
    return float(_edit_codes(int(n))[int(d)])


def matching_costs(cost: NDArray[np.float64]) -> list[tuple[float, NDArray[np.int64]]]:
    """[(minimum total cost, row of each founder or -1)] of bipartite matchings of every size m = 0..min(F, K)
    between founders (rows of ``cost``, non-negative) and panel rows (columns): successive shortest augmenting paths
    from a source through founders and rows to a sink, Dijkstra on reduced costs with Johnson potentials (dense,
    O((F + K)^2) per augmentation, O(K^3) in all). Lowest node index wins equal distances (deterministic)."""
    cost = np.ascontiguousarray(cost, dtype=np.float64)
    totals, assignments = _matching_costs(cost)
    return [(float(totals[m]), assignments[m].copy()) for m in range(len(totals))]


def _optimal_matching_support(
    cost: NDArray[np.float64], assignment: NDArray[np.int64], opt_total: float
) -> tuple[NDArray[np.bool_], tuple[tuple[int, ...], ...]]:
    """Exact support of all minimum-cost size-``m`` matchings via size-preserving residual shortest paths (A37-12).

    In the residual network of an optimal size-``m`` matching ``M`` (nodes: source, founders ``0..F-1``, rows
    ``0..K-1``, sink), any alternative optimal size-``m`` matching differs from ``M`` by vertex-disjoint zero-cost
    directed cycles:
    - A matched row ``r`` is unmatched in some optimal size-``m`` matching iff ``dist(r -> sink) <= tol``
      (closing residual arc ``sink -> r``).
    - An unmatched edge ``(f, r)`` belongs to some optimal size-``m`` matching iff ``cost[f, r] + dist(r -> f) <= tol``
      (closing forward arc ``f -> r``).

    Returns ``(always_claimed bool[K], claimers tuple[tuple[int, ...], ...])`` in O((F + K)^3).
    """
    f_count, k = cost.shape
    always_claimed = np.zeros(k, dtype=np.bool_)
    match_f = np.asarray(assignment, dtype=np.int64)
    if f_count == 0 or k == 0 or not np.any(match_f >= 0):
        return always_claimed, tuple(() for _ in range(k))
    match_r = np.full(k, -1, dtype=np.int64)
    for f in range(f_count):
        r = int(match_f[f])
        if r >= 0:
            match_r[r] = f
    n = f_count + k + 2
    source, sink = 0, n - 1
    dist = np.full((n, n), np.inf, dtype=np.float64)
    np.fill_diagonal(dist, 0.0)
    for f in range(f_count):
        fn = 1 + f
        if match_f[f] < 0:
            dist[source, fn] = 0.0
        else:
            dist[fn, source] = 0.0
    for r in range(k):
        rn = 1 + f_count + r
        if match_r[r] < 0:
            dist[rn, sink] = 0.0
        else:
            dist[sink, rn] = 0.0
    for f in range(f_count):
        fn = 1 + f
        mr = int(match_f[f])
        for r in range(k):
            rn = 1 + f_count + r
            if mr == r:
                dist[rn, fn] = -float(cost[f, r])
            else:
                dist[fn, rn] = float(cost[f, r])
    for mid in range(n):
        np.minimum(dist, dist[:, mid : mid + 1] + dist[mid : mid + 1, :], out=dist)
        np.fill_diagonal(dist, 0.0)
    finite_costs = cost[np.isfinite(cost)]
    max_cost = float(np.max(np.abs(finite_costs))) if finite_costs.size else 0.0
    scale = max(1.0, abs(float(opt_total)) if math.isfinite(float(opt_total)) else 0.0, max_cost)
    tol = DESCRIPTION_TIE * scale
    claimers: list[tuple[int, ...]] = []
    for r in range(k):
        rn = 1 + f_count + r
        always_claimed[r] = (match_r[r] >= 0) and (dist[rn, sink] > tol)
        opts: list[int] = []
        for f in range(f_count):
            c_fr = float(cost[f, r])
            d_rf = float(dist[rn, 1 + f])
            if match_f[f] == r or (math.isfinite(c_fr) and math.isfinite(d_rf) and c_fr + d_rf <= tol):
                opts.append(f)
        claimers.append(tuple(opts))
    return always_claimed, tuple(claimers)


@kernel(overloads="f64[2]", cache=True, nogil=True)
def _matching_costs(cost):
    f_count, k = cost.shape
    n = f_count + k + 2
    source, sink = 0, n - 1
    steps = min(f_count, k)
    totals = np.zeros(steps + 1)
    assignments = np.full((steps + 1, f_count), -1, dtype=np.int64)
    match_f = np.full(f_count, -1, dtype=np.int64)
    match_r = np.full(k, -1, dtype=np.int64)
    height = np.zeros(n)
    filled = 0
    cost_scale = 1.0
    for f in range(f_count):
        for r in range(k):
            c = cost[f, r]
            if np.isfinite(c) and abs(c) > cost_scale:
                cost_scale = abs(c)
    for f in range(f_count):
        for r in range(k):
            c = cost[f, r]
            if np.isfinite(c) and c < -1e-9 * cost_scale:
                raise ValueError("matching costs must be non-negative")
    for step in range(steps):
        dist = np.full(n, np.inf)
        prev = np.full(n, -1, dtype=np.int64)
        done = np.zeros(n, dtype=np.bool_)
        dist[source] = 0.0
        while True:
            u = -1
            best = np.inf
            for v in range(n):
                if not done[v] and dist[v] < best:
                    best = dist[v]
                    u = v
            if u < 0:
                break
            done[u] = True
            if u == source:
                for f in range(f_count):
                    v = 1 + f
                    if match_f[f] < 0 and not done[v]:
                        reduced = height[u] - height[v]
                        if reduced < 0.0:
                            reduced = 0.0
                        value = dist[u] + reduced
                        scale = 1.0
                        if abs(dist[u]) > scale:
                            scale = abs(dist[u])
                        if abs(height[u]) > scale:
                            scale = abs(height[u])
                        if abs(height[v]) > scale:
                            scale = abs(height[v])
                        if value < dist[v] - MATCHING_SLACK * scale:
                            dist[v] = value
                            prev[v] = u
            elif u <= f_count:
                f = u - 1
                for r in range(k):
                    v = 1 + f_count + r
                    if match_f[f] != r and not done[v]:
                        edge_cost = cost[f, r]
                        if not np.isfinite(edge_cost):
                            continue
                        reduced = edge_cost + height[u] - height[v]
                        if reduced < 0.0:
                            reduced = 0.0
                        value = dist[u] + reduced
                        scale = 1.0
                        if abs(dist[u]) > scale:
                            scale = abs(dist[u])
                        if abs(edge_cost) > scale:
                            scale = abs(edge_cost)
                        if abs(height[u]) > scale:
                            scale = abs(height[u])
                        if abs(height[v]) > scale:
                            scale = abs(height[v])
                        if value < dist[v] - MATCHING_SLACK * scale:
                            dist[v] = value
                            prev[v] = u
            elif u < sink:
                r = u - 1 - f_count
                if match_r[r] >= 0:
                    g = match_r[r]
                    v = 1 + g
                    edge_cost = -cost[g, r]
                else:
                    v = sink
                    edge_cost = 0.0
                if not done[v] and np.isfinite(edge_cost):
                    reduced = edge_cost + height[u] - height[v]
                    if reduced < 0.0:
                        reduced = 0.0
                    value = dist[u] + reduced
                    scale = 1.0
                    if abs(dist[u]) > scale:
                        scale = abs(dist[u])
                    if abs(edge_cost) > scale:
                        scale = abs(edge_cost)
                    if abs(height[u]) > scale:
                        scale = abs(height[u])
                    if abs(height[v]) > scale:
                        scale = abs(height[v])
                    if value < dist[v] - MATCHING_SLACK * scale:
                        dist[v] = value
                        prev[v] = u
        if not dist[sink] < np.inf:
            break
        # The path back from the sink alternates row, founder, row, ... ; each (founder, next row) pair matches.
        v = prev[sink]
        hops = 0
        while v != source:
            hops += 1
            if hops > n or v < 0 or prev[v] < 0:
                raise RuntimeError("matching backtrack exceeded graph size")
            r = v - 1 - f_count
            f = prev[v] - 1
            match_f[f] = r
            match_r[r] = f
            v = prev[prev[v]]
        for v in range(n):
            if dist[v] < np.inf:
                height[v] += dist[v]
        total = 0.0
        for f in range(f_count):
            if match_f[f] >= 0:
                total += cost[f, match_f[f]]
        filled = step + 1
        totals[filled] = total
        assignments[filled] = match_f
    return totals[: filled + 1], assignments[: filled + 1]


@kernel(overloads="f64[2]", cache=True, nogil=True)
def _matching_sensitivities(cost):
    """_matching_costs plus, after every augmentation m, the exact one-row sensitivities of the size-m optimum.
    The size-m optimal row sets of a bipartite assignment form a valuated
    matroid layer, so the optimum without row j is the size-m optimum with j exchanged for one row, and the optimum
    with an extra row b is the size-m optimum with one row exchanged for b. In the residual network of the size-m
    optimum (valid Johnson potentials ``height``) these exchanges are cycles through the sink:
      drop_delta[m, j] = dist(j -> sink) (0 when j is unmatched): g_{R-j}(m) = g(m) + drop_delta[m, j];
      add_rho[m, f] = min over matched rows x of dist(x -> f): g_{R+b}(m) = g(m) + min(0, min_f add_rho[m, f] + c_fb);
      add_sigma[f] = dist(source -> f) after the last augmentation (the size min(F, K) + 1 optimum of R + b).
    Three dense Dijkstras per augmentation cost O(min(F, K) (F + K)^2) in all, the cost of one matching.
    Augmentations follow _matching_costs (same relaxations, same order), so the cardinality costs agree."""
    f_count, k = cost.shape
    n = f_count + k + 2
    source, sink = 0, n - 1
    steps = min(f_count, k)
    totals = np.zeros(steps + 1)
    drop_delta = np.zeros((steps + 1, k))
    add_rho = np.full((steps + 1, f_count), np.inf)
    add_sigma = np.full(f_count, np.inf)
    match_f = np.full(f_count, -1, dtype=np.int64)
    match_r = np.full(k, -1, dtype=np.int64)
    height = np.zeros(n)
    filled = 0
    key = np.empty(n)
    done = np.zeros(n, dtype=np.bool_)
    cost_scale = 1.0
    for f in range(f_count):
        for r in range(k):
            c = cost[f, r]
            if np.isfinite(c) and abs(c) > cost_scale:
                cost_scale = abs(c)
    for f in range(f_count):
        for r in range(k):
            c = cost[f, r]
            if np.isfinite(c) and c < -1e-9 * cost_scale:
                raise ValueError("matching costs must be non-negative")
    for step in range(steps):
        dist = np.full(n, np.inf)
        prev = np.full(n, -1, dtype=np.int64)
        settled = np.zeros(n, dtype=np.bool_)
        dist[source] = 0.0
        while True:
            u = -1
            best = np.inf
            for v in range(n):
                if not settled[v] and dist[v] < best:
                    best = dist[v]
                    u = v
            if u < 0:
                break
            settled[u] = True
            if u == source:
                for f in range(f_count):
                    v = 1 + f
                    if match_f[f] < 0 and not settled[v]:
                        reduced = height[u] - height[v]
                        if reduced < 0.0:
                            reduced = 0.0
                        value = dist[u] + reduced
                        scale = 1.0
                        if abs(dist[u]) > scale:
                            scale = abs(dist[u])
                        if abs(height[u]) > scale:
                            scale = abs(height[u])
                        if abs(height[v]) > scale:
                            scale = abs(height[v])
                        if value < dist[v] - MATCHING_SLACK * scale:
                            dist[v] = value
                            prev[v] = u
            elif u <= f_count:
                f = u - 1
                for r in range(k):
                    v = 1 + f_count + r
                    if match_f[f] != r and not settled[v]:
                        edge_cost = cost[f, r]
                        if not np.isfinite(edge_cost):
                            continue
                        reduced = edge_cost + height[u] - height[v]
                        if reduced < 0.0:
                            reduced = 0.0
                        value = dist[u] + reduced
                        scale = 1.0
                        if abs(dist[u]) > scale:
                            scale = abs(dist[u])
                        if abs(edge_cost) > scale:
                            scale = abs(edge_cost)
                        if abs(height[u]) > scale:
                            scale = abs(height[u])
                        if abs(height[v]) > scale:
                            scale = abs(height[v])
                        if value < dist[v] - MATCHING_SLACK * scale:
                            dist[v] = value
                            prev[v] = u
            elif u < sink:
                r = u - 1 - f_count
                if match_r[r] >= 0:
                    g = match_r[r]
                    v = 1 + g
                    edge_cost = -cost[g, r]
                else:
                    v = sink
                    edge_cost = 0.0
                if not settled[v] and np.isfinite(edge_cost):
                    reduced = edge_cost + height[u] - height[v]
                    if reduced < 0.0:
                        reduced = 0.0
                    value = dist[u] + reduced
                    scale = 1.0
                    if abs(dist[u]) > scale:
                        scale = abs(dist[u])
                    if abs(edge_cost) > scale:
                        scale = abs(edge_cost)
                    if abs(height[u]) > scale:
                        scale = abs(height[u])
                    if abs(height[v]) > scale:
                        scale = abs(height[v])
                    if value < dist[v] - MATCHING_SLACK * scale:
                        dist[v] = value
                        prev[v] = u
        if not dist[sink] < np.inf:
            break
        v = prev[sink]
        hops = 0
        while v != source:
            hops += 1
            if hops > n or v < 0 or prev[v] < 0:
                raise RuntimeError("matching backtrack exceeded graph size")
            r = v - 1 - f_count
            f = prev[v] - 1
            match_f[f] = r
            match_r[r] = f
            v = prev[prev[v]]
        max_dist = 0.0
        for v in range(n):
            if dist[v] < np.inf and dist[v] > max_dist:
                max_dist = dist[v]
        for v in range(n):
            height[v] += dist[v] if dist[v] < np.inf else max_dist
        total = 0.0
        for f in range(f_count):
            if match_f[f] >= 0:
                total += cost[f, match_f[f]]
        filled = step + 1
        totals[filled] = total
        # Drop sensitivities: reverse Dijkstra toward the sink over the residual arcs (reduced costs >= 0):
        # r -> sink (r unmatched), f -> r ((f, r) unmatched), r -> f ((f, r) matched), source -> f (f unmatched),
        # f -> source (f matched). Arcs out of the sink are not used.
        for v in range(n):
            key[v] = np.inf
            done[v] = False
        key[sink] = 0.0
        while True:
            u = -1
            best = np.inf
            for v in range(n):
                if not done[v] and key[v] < best:
                    best = key[v]
                    u = v
            if u < 0:
                break
            done[u] = True
            if u == sink:
                for r in range(k):
                    if match_r[r] < 0:
                        w = 1 + f_count + r
                        reduced = height[w] - height[u]
                        if reduced < 0.0:
                            reduced = 0.0
                        value = key[u] + reduced
                        if not done[w] and value < key[w]:
                            key[w] = value
            elif u > f_count:
                r = u - 1 - f_count
                for f in range(f_count):
                    if match_f[f] != r:
                        if not np.isfinite(cost[f, r]):
                            continue
                        w = 1 + f
                        reduced = cost[f, r] + height[w] - height[u]
                        if reduced < 0.0:
                            reduced = 0.0
                        value = key[u] + reduced
                        if not done[w] and value < key[w]:
                            key[w] = value
            elif u >= 1:
                f = u - 1
                if match_f[f] >= 0:
                    w = 1 + f_count + match_f[f]
                    reduced = -cost[f, match_f[f]] + height[w] - height[u]
                else:
                    w = source
                    reduced = height[w] - height[u]
                if reduced < 0.0:
                    reduced = 0.0
                value = key[u] + reduced
                if not done[w] and value < key[w]:
                    key[w] = value
            else:
                for f in range(f_count):
                    if match_f[f] >= 0:
                        w = 1 + f
                        reduced = height[w] - height[u]
                        if reduced < 0.0:
                            reduced = 0.0
                        value = key[u] + reduced
                        if not done[w] and value < key[w]:
                            key[w] = value
        for r in range(k):
            w = 1 + f_count + r
            if match_r[r] < 0:
                drop_delta[filled, r] = 0.0
            elif key[w] < np.inf:
                drop_delta[filled, r] = key[w] - height[w] + height[sink]
            else:
                drop_delta[filled, r] = np.inf
        # Add sensitivities: forward Dijkstra from every matched row x (initial key -height[x]) over the residual
        # arcs other than those of the sink.
        for v in range(n):
            key[v] = np.inf
            done[v] = False
        for r in range(k):
            if match_r[r] >= 0:
                key[1 + f_count + r] = -height[1 + f_count + r]
        while True:
            u = -1
            best = np.inf
            for v in range(n - 1):
                if not done[v] and key[v] < best:
                    best = key[v]
                    u = v
            if u < 0:
                break
            done[u] = True
            if u == source:
                for f in range(f_count):
                    if match_f[f] < 0:
                        w = 1 + f
                        reduced = height[u] - height[w]
                        if reduced < 0.0:
                            reduced = 0.0
                        value = key[u] + reduced
                        if not done[w] and value < key[w]:
                            key[w] = value
            elif u <= f_count:
                f = u - 1
                for r in range(k):
                    if match_f[f] != r:
                        if not np.isfinite(cost[f, r]):
                            continue
                        w = 1 + f_count + r
                        reduced = cost[f, r] + height[u] - height[w]
                        if reduced < 0.0:
                            reduced = 0.0
                        value = key[u] + reduced
                        if not done[w] and value < key[w]:
                            key[w] = value
                if match_f[f] >= 0:
                    reduced = height[u] - height[source]
                    if reduced < 0.0:
                        reduced = 0.0
                    value = key[u] + reduced
                    if not done[source] and value < key[source]:
                        key[source] = value
            else:
                r = u - 1 - f_count
                if match_r[r] >= 0:
                    g = match_r[r]
                    w = 1 + g
                    reduced = -cost[g, r] + height[u] - height[w]
                    if reduced < 0.0:
                        reduced = 0.0
                    value = key[u] + reduced
                    if not done[w] and value < key[w]:
                        key[w] = value
        for f in range(f_count):
            if key[1 + f] < np.inf:
                add_rho[filled, f] = key[1 + f] + height[1 + f]
    # One more augmenting step's distances from the source to every founder (no sink arcs);
    # computed even when sparse (+inf) costs stopped augmentation at filled < min(F, K).
    for v in range(n):
        key[v] = np.inf
        done[v] = False
    key[source] = 0.0
    while True:
        u = -1
        best = np.inf
        for v in range(n - 1):
            if not done[v] and key[v] < best:
                best = key[v]
                u = v
        if u < 0:
            break
        done[u] = True
        if u == source:
            for f in range(f_count):
                if match_f[f] < 0:
                    w = 1 + f
                    reduced = height[u] - height[w]
                    if reduced < 0.0:
                        reduced = 0.0
                    value = key[u] + reduced
                    if not done[w] and value < key[w]:
                        key[w] = value
        elif u <= f_count:
            f = u - 1
            for r in range(k):
                if match_f[f] != r:
                    if not np.isfinite(cost[f, r]):
                        continue
                    w = 1 + f_count + r
                    reduced = cost[f, r] + height[u] - height[w]
                    if reduced < 0.0:
                        reduced = 0.0
                    value = key[u] + reduced
                    if not done[w] and value < key[w]:
                        key[w] = value
        else:
            r = u - 1 - f_count
            if match_r[r] >= 0:
                g = match_r[r]
                w = 1 + g
                reduced = -cost[g, r] + height[u] - height[w]
                if reduced < 0.0:
                    reduced = 0.0
                value = key[u] + reduced
                if not done[w] and value < key[w]:
                    key[w] = value
    for f in range(f_count):
        if key[1 + f] < np.inf:
            add_sigma[f] = key[1 + f] + height[1 + f] - height[source]
    return (
        totals[: filled + 1],
        drop_delta[: filled + 1],
        add_rho[: filled + 1],
        add_sigma,
    )


@kernel(overloads="b[2], i64[1]*4, i64", cache=True, nogil=True)
def _build_rstar_dominators(edges, match_row, match_f, f_ptr, f_rows, r_star):
    """Exact O(K^2 F + K^3) dominator-tree and ``max_avoid`` preprocessing for one unmatched row ``r_star`` of a
    maximum matching ``M_0`` in the directed alternating graph ``D`` on founders (``f -> f'`` when ``f`` is matched
    to row ``r = match_f[f]`` and ``edges[r, f']``).

    Returns ``(reach bool[K], lca_depth int64[K, K], max_avoid int64[K, F])``:
    - ``reach[r]``: ``match_row[r]`` is reachable from ``N(r_star)`` in ``D``.
    - ``lca_depth[i, j]``: depth of ``LCA(match_row[i], match_row[j])`` in the dominator tree rooted at ``r_star``
      (0 when no founder dominates both).
    - ``max_avoid[r, f]``: largest ``b`` in ``0..d-1`` such that ``f`` reaches ``match_row[r]`` in ``D`` avoiding
      its ``b`` shallowest dominators (``-1`` if unreachable).
    """
    k, f_count = edges.shape
    reach = np.zeros(k, dtype=np.bool_)
    in_b0 = np.zeros(f_count, dtype=np.bool_)
    queue = np.empty(f_count, dtype=np.int64)
    q_head = 0
    q_tail = 0
    for f in range(f_count):
        if edges[r_star, f] and not in_b0[f]:
            in_b0[f] = True
            queue[q_tail] = f
            q_tail += 1
    while q_head < q_tail:
        u = queue[q_head]
        q_head += 1
        ru = match_f[u]
        if ru < 0:
            continue
        reach[ru] = True
        for z in range(f_count):
            if edges[ru, z] and not in_b0[z]:
                in_b0[z] = True
                queue[q_tail] = z
                q_tail += 1

    b_rows = np.empty(k, dtype=np.int64)
    nb = 0
    for r in range(k):
        if reach[r]:
            b_rows[nb] = r
            nb += 1

    dom = np.zeros((k, k), dtype=np.bool_)
    dom_depth = np.zeros(k, dtype=np.int64)
    vis = np.empty(f_count, dtype=np.bool_)
    for idx in range(nb):
        fv = match_row[b_rows[idx]]
        rv = b_rows[idx]
        for f in range(f_count):
            vis[f] = False
        q_head = 0
        q_tail = 0
        for f in range(f_count):
            if f != fv and edges[r_star, f] and not vis[f]:
                vis[f] = True
                queue[q_tail] = f
                q_tail += 1
        while q_head < q_tail:
            u = queue[q_head]
            q_head += 1
            ru = match_f[u]
            if ru < 0:
                continue
            for z in range(f_count):
                if z != fv and edges[ru, z] and not vis[z]:
                    vis[z] = True
                    queue[q_tail] = z
                    q_tail += 1
        for jdx in range(nb):
            rw = b_rows[jdx]
            if not vis[match_row[rw]]:
                dom[rv, rw] = True
                dom_depth[rw] += 1

    lca_depth = np.zeros((k, k), dtype=np.int64)
    for a in range(nb):
        ri = b_rows[a]
        lca_depth[ri, ri] = dom_depth[ri]
        for b in range(a + 1, nb):
            rj = b_rows[b]
            best = 0
            for c in range(nb):
                rv = b_rows[c]
                if dom[rv, ri] and dom[rv, rj] and dom_depth[rv] > best:
                    best = dom_depth[rv]
            lca_depth[ri, rj] = best
            lca_depth[rj, ri] = best

    max_avoid = np.full((k, f_count), -1, dtype=np.int64)
    chain = np.empty(k, dtype=np.int64)
    rank = np.empty(f_count, dtype=np.int64)
    for a in range(nb):
        ri = b_rows[a]
        d = dom_depth[ri]
        for c in range(nb):
            rv = b_rows[c]
            if dom[rv, ri]:
                chain[dom_depth[rv] - 1] = match_row[rv]
        for f in range(f_count):
            rank[f] = d + 1
        for step in range(d):
            rank[chain[step]] = step + 1
        # Unlock dominators deepest-first so each founder enters the reverse BFS queue at most once.
        for b in range(d - 1, -1, -1):
            unlock = chain[b]
            q_head = 0
            q_tail = 0
            if b == d - 1:
                can_go = True
            else:
                ru = match_f[unlock]
                can_go = False
                for z in range(f_count):
                    if edges[ru, z] and max_avoid[ri, z] > b:
                        can_go = True
                        break
            if can_go:
                max_avoid[ri, unlock] = b
                queue[0] = unlock
                q_tail = 1
            while q_head < q_tail:
                u = queue[q_head]
                q_head += 1
                for p_idx in range(f_ptr[u], f_ptr[u + 1]):
                    v = match_row[f_rows[p_idx]]
                    if max_avoid[ri, v] < 0 and rank[v] > b:
                        max_avoid[ri, v] = b
                        queue[q_tail] = v
                        q_tail += 1
    return reach, lca_depth, max_avoid


@kernel(overloads="f64[2]*2, i64[1]*3, f64[1]*2", cache=True, nogil=True)
def _merge_codes_exact(cost, row_cost, first, second, which, dictionary, code_sums):
    """Exact (free rows, edit code) of the merge panels ``which`` (rows first[m], second[m] of the incumbent's cost
    matrix ``cost`` [F, K] replaced by one row with founder codes row_cost[m]), using a zero-allocation contracted
    bipartite successive-shortest-augmenting-path solver on the ``K - 1`` columns with exact convexity early stopping
    under the description rule of ContextFounders._description."""
    f_count, k = cost.shape
    rows = k - 1
    n_which = len(which)
    free = np.zeros(n_which, dtype=np.int64)
    code = np.zeros(n_which, dtype=np.float64)
    if n_which == 0:
        return free, code
    steps = f_count if f_count < rows else rows
    if steps == 0:
        for t in range(n_which):
            free[t] = rows
            code[t] = 0.0
        return free, code

    # Validate non-negativity once across cost and queried row_cost (matches _matching_costs).
    cost_scale = 1.0
    for f in range(f_count):
        for r in range(k):
            c = cost[f, r]
            if np.isfinite(c) and abs(c) > cost_scale:
                cost_scale = abs(c)
    for t in range(n_which):
        m = which[t]
        for f in range(f_count):
            c = row_cost[m, f]
            if np.isfinite(c) and abs(c) > cost_scale:
                cost_scale = abs(c)
    neg_tol = -1e-9 * cost_scale
    for f in range(f_count):
        for r in range(k):
            c = cost[f, r]
            if np.isfinite(c) and c < neg_tol:
                raise ValueError("matching costs must be non-negative")
    for t in range(n_which):
        m = which[t]
        for f in range(f_count):
            c = row_cost[m, f]
            if np.isfinite(c) and c < neg_tol:
                raise ValueError("matching costs must be non-negative")

    # Reusable scratch buffers (zero heap allocations inside the merge / augmentation loops).
    panel = np.empty((f_count, rows), dtype=np.float64)
    totals = np.empty(steps + 1, dtype=np.float64)
    match_f = np.empty(f_count, dtype=np.int64)
    match_r = np.empty(rows, dtype=np.int64)
    h_f = np.empty(f_count, dtype=np.float64)
    h_r = np.empty(rows, dtype=np.float64)
    dist_r = np.empty(rows, dtype=np.float64)
    from_f = np.empty(rows, dtype=np.int64)
    settled_r = np.empty(rows, dtype=np.bool_)

    for t in range(n_which):
        m = which[t]
        fi = first[m]
        sj = second[m]
        col = 0
        for r in range(k):
            if r != fi and r != sj:
                for f in range(f_count):
                    panel[f, col] = cost[f, r]
                col += 1
        for f in range(f_count):
            panel[f, col] = row_cost[m, f]

        for f in range(f_count):
            match_f[f] = -1
            h_f[f] = 0.0
        for r in range(rows):
            match_r[r] = -1
            h_r[r] = 0.0

        offset = code_sums[m]
        totals[0] = 0.0
        best = dictionary[rows] + offset
        filled = 0

        for step in range(steps):
            for r in range(rows):
                dist_r[r] = np.inf
                from_f[r] = -1
                settled_r[r] = False

            # Relax all columns from all unmatched founders (each has potential h_f[f] == 0 and dist 0).
            for f in range(f_count):
                if match_f[f] < 0:
                    for r in range(rows):
                        c = panel[f, r]
                        if not np.isfinite(c):
                            continue
                        red = c - h_r[r]
                        if red < 0.0:
                            red = 0.0
                        if red < dist_r[r]:
                            dist_r[r] = red
                            from_f[r] = f

            # Contracted column-only Dijkstra: stop on the first settled unmatched column.
            end_r = -1
            d_sink = np.inf
            while True:
                u_r = -1
                d_u = np.inf
                for r in range(rows):
                    if not settled_r[r] and dist_r[r] < d_u:
                        d_u = dist_r[r]
                        u_r = r
                if u_r < 0:
                    break
                f_u = match_r[u_r]
                if f_u < 0:
                    end_r = u_r
                    d_sink = d_u
                    break
                settled_r[u_r] = True
                hf = h_f[f_u]
                for r in range(rows):
                    if not settled_r[r]:
                        c = panel[f_u, r]
                        if not np.isfinite(c):
                            continue
                        red = c + hf - h_r[r]
                        if red < 0.0:
                            red = 0.0
                        val = d_u + red
                        if val < dist_r[r]:
                            dist_r[r] = val
                            from_f[r] = f_u

            if end_r < 0:
                break

            # Update Johnson potentials using pre-augmentation matching (preserves h_f[unmatched]=0, h_r[unmatched]=h_sink).
            for r in range(rows):
                delta = dist_r[r] if settled_r[r] else d_sink
                h_r[r] += delta
                f_m = match_r[r]
                if f_m >= 0:
                    h_f[f_m] += delta

            # Augment matching back from end_r to an unmatched founder.
            cur_r = end_r
            while cur_r >= 0:
                f_prev = from_f[cur_r]
                next_r = match_f[f_prev]
                match_f[f_prev] = cur_r
                match_r[cur_r] = f_prev
                cur_r = next_r

            total = 0.0
            for f in range(f_count):
                mr = match_f[f]
                if mr >= 0:
                    total += panel[f, mr]
            filled = step + 1
            totals[filled] = total
            val_s = total + dictionary[rows - filled] + offset
            if val_s < best:
                best = val_s

            # Exact convexity early stopping: marginal augmentation cost is non-decreasing.
            if filled < steps:
                inc = total - totals[filled - 1]
                margin = 1e-9 * (1.0 + abs(total))
                inc_lb = inc - margin
                if inc_lb < 0.0:
                    inc_lb = 0.0
                band_cur = best + DESCRIPTION_TIE * (1.0 if abs(best) < 1.0 else abs(best))
                can_reach = False
                for sz in range(filled + 1, steps + 1):
                    lb_sz = total + float(sz - filled) * inc_lb + dictionary[rows - sz] + offset
                    if lb_sz <= band_cur:
                        can_reach = True
                        break
                if not can_reach:
                    break

        band = best + DESCRIPTION_TIE * (1.0 if abs(best) < 1.0 else abs(best))
        chosen = 0
        for size in range(filled + 1):
            if totals[size] + dictionary[rows - size] + offset <= band:
                chosen = size
        free[t] = rows - chosen
        code[t] = totals[chosen]
    return free, code


@kernel(overloads="b[2], i64[1]*2, f64[1], f64[2], i64[1]*2, f64[1], i64, f64[1]", cache=True, nogil=True)
def _merge_certificates(edges, match_row, match_f, minimum, row_cost, first, second, dictionary, top, code_sums):
    """For every merge m: the independent-minima certificate (``certified[m]``) and then its exact (free, code), else
    the sorted-minima lower bound of its description length (``lower[m]``). Compiled batch of
    the independent-minima certificate and the sorted row-minima lower bound. ``code_sums[m]``: the merged panel's
    rows' own codes; the tie band is scaled on the whole description, as in _shortest_description. The returned
    lower bound is in the transformed units (without code_sums).

    Pre-sorts ``minimum`` once (O(K) linear merge per candidate instead of O(K log K)) and precomputes exact
    O(K^2 F) alternating-path reachability plus (when ``total_matched`` is ``k - 1`` or ``k - 2``)
    ``_build_rstar_dominators`` (dominator tree and incremental ``max_avoid`` reverse BFS) so every merge is
    certified in O(F), keeping total cost O(K^2 F + K^3 + M (K + F)) = O(K^3)."""
    k, f_count = edges.shape
    count = len(first)
    certified = np.zeros(count, dtype=np.bool_)
    free = np.zeros(count, dtype=np.int64)
    code = np.zeros(count)
    lower = np.zeros(count)
    rows = k - 1
    sums = np.empty(top + 1)
    extra = np.empty(f_count, dtype=np.bool_)
    # Pre-sort incumbent row minima once (O(K^2), K <= 30) so each merge builds sorted prefix sums in O(K).
    min_order = np.empty(k, dtype=np.int64)
    for r in range(k):
        min_order[r] = r
    for a in range(1, k):
        key_r = min_order[a]
        key_v = minimum[key_r]
        pos = a - 1
        while pos >= 0 and minimum[min_order[pos]] > key_v:
            min_order[pos + 1] = min_order[pos]
            pos -= 1
        min_order[pos + 1] = key_r
    total_matched = 0
    unm1 = -1
    unm2 = -1
    for r in range(k):
        if match_row[r] >= 0:
            total_matched += 1
        elif unm1 < 0:
            unm1 = r
        else:
            unm2 = r
    can_ever_saturate = rows <= f_count and total_matched >= rows - 1
    # Exact alternating-path reachability in O(K^2 F):
    # reach_unm[f] = founder f can reach an unmatched founder along M_0-alternating paths.
    # reach_row[r, f] = founder f can reach match_row[r] along M_0-alternating paths.
    reach_unm = np.zeros(f_count, dtype=np.bool_)
    reach_row = np.zeros((k, f_count), dtype=np.bool_)
    r1_reach = np.empty(0, dtype=np.bool_)
    r2_reach = np.empty(0, dtype=np.bool_)
    lca_depth = np.empty((0, 0), dtype=np.int64)
    max_avoid = np.empty((0, 0), dtype=np.int64)
    pair_sat = np.empty((0, 0), dtype=np.bool_)
    if can_ever_saturate and f_count > 0:
        # Build CSR reverse adjacency: for each founder f, matched rows r with edges[r, f].
        f_ptr = np.zeros(f_count + 1, dtype=np.int64)
        for r in range(k):
            if match_row[r] >= 0:
                for f in range(f_count):
                    if edges[r, f]:
                        f_ptr[f + 1] += 1
        for f in range(f_count):
            f_ptr[f + 1] += f_ptr[f]
        f_rows = np.empty(f_ptr[f_count], dtype=np.int64)
        f_cur = f_ptr.copy()
        for r in range(k):
            if match_row[r] >= 0:
                for f in range(f_count):
                    if edges[r, f]:
                        f_rows[f_cur[f]] = r
                        f_cur[f] += 1
        queue = np.empty(f_count, dtype=np.int64)
        # BFS from all unmatched founders.
        q_head = 0
        q_tail = 0
        for f in range(f_count):
            if match_f[f] < 0:
                reach_unm[f] = True
                queue[q_tail] = f
                q_tail += 1
        while q_head < q_tail:
            u = queue[q_head]
            q_head += 1
            for p_idx in range(f_ptr[u], f_ptr[u + 1]):
                v = match_row[f_rows[p_idx]]
                if not reach_unm[v]:
                    reach_unm[v] = True
                    queue[q_tail] = v
                    q_tail += 1
        # BFS from each matched row's partner match_row[r_t].
        for r_t in range(k):
            ft = match_row[r_t]
            if ft < 0:
                continue
            q_head = 0
            q_tail = 1
            reach_row[r_t, ft] = True
            queue[0] = ft
            while q_head < q_tail:
                u = queue[q_head]
                q_head += 1
                for p_idx in range(f_ptr[u], f_ptr[u + 1]):
                    v = match_row[f_rows[p_idx]]
                    if not reach_row[r_t, v]:
                        reach_row[r_t, v] = True
                        queue[q_tail] = v
                        q_tail += 1
        if total_matched == k - 1 or total_matched == k - 2:
            r1_reach, lca_depth, max_avoid = _build_rstar_dominators(
                edges, match_row, match_f, f_ptr, f_rows, np.int64(unm1)
            )
        if total_matched == k - 2:
            r2_reach = np.zeros(k, dtype=np.bool_)
            for r_t in range(k):
                if match_row[r_t] >= 0:
                    for f in range(f_count):
                        if edges[unm2, f] and reach_row[r_t, f]:
                            r2_reach[r_t] = True
                            break
            pair_sat = np.zeros((k, k), dtype=np.bool_)
            for a in range(k):
                if a == unm1 or a == unm2:
                    continue
                ra = r1_reach[a]
                for b in range(a + 1, k):
                    if b == unm1 or b == unm2:
                        continue
                    rb = r1_reach[b]
                    ok = False
                    if ra and rb:
                        du = lca_depth[a, b]
                        for f in range(f_count):
                            if edges[unm2, f] and (max_avoid[a, f] >= du or max_avoid[b, f] >= du):
                                ok = True
                                break
                    elif ra:
                        ok = r2_reach[b]
                    elif rb:
                        ok = r2_reach[a]
                    pair_sat[a, b] = ok
                    pair_sat[b, a] = ok
    for m in range(count):
        i, j = first[m], second[m]
        smallest = np.inf
        for f in range(f_count):
            v = row_cost[m, f]
            if v < smallest:
                smallest = v
        for f in range(f_count):
            extra[f] = row_cost[m, f] == smallest
        inserted = False
        n_taken = 0
        running = 0.0
        sums[0] = 0.0
        for pos in range(k):
            if n_taken == top:
                break
            r = min_order[pos]
            if r == i or r == j:
                continue
            val = minimum[r]
            if (not inserted) and smallest <= val:
                running += smallest
                n_taken += 1
                sums[n_taken] = running
                inserted = True
                if n_taken == top:
                    break
            running += val
            n_taken += 1
            sums[n_taken] = running
        if (not inserted) and n_taken < top:
            running += smallest
            n_taken += 1
            sums[n_taken] = running
        best = np.inf
        for size in range(top + 1):
            cand = sums[size] + dictionary[rows - size]
            if cand < best:
                best = cand
        lower[m] = best
        if can_ever_saturate:
            fi = match_row[i]
            fj = match_row[j]
            rem_matched = total_matched - (1 if fi >= 0 else 0) - (1 if fj >= 0 else 0)
            is_sat = False
            if rem_matched == k - 2:
                # Exact O(F) check via precomputed reachability: a saturating matching exists iff some
                # f with extra[f] reaches F_unmatched U {fi, fj} in the M_0 alternating graph.
                for f in range(f_count):
                    if extra[f] and (reach_unm[f] or (fi >= 0 and reach_row[i, f]) or (fj >= 0 and reach_row[j, f])):
                        is_sat = True
                        break
            elif total_matched == k - 1:
                # Case 2b: unm1 not in {i, j}; disjoint paths from {unm1, extra} to F_unm U {fi, fj}.
                ri = r1_reach[i]
                rj = r1_reach[j]
                if ri and rj:
                    du = lca_depth[i, j]
                    for f in range(f_count):
                        if extra[f] and (reach_unm[f] or max_avoid[i, f] >= du or max_avoid[j, f] >= du):
                            is_sat = True
                            break
                elif ri:
                    for f in range(f_count):
                        if extra[f] and (reach_unm[f] or reach_row[j, f]):
                            is_sat = True
                            break
                elif rj:
                    for f in range(f_count):
                        if extra[f] and (reach_unm[f] or reach_row[i, f]):
                            is_sat = True
                            break
            else:
                # Case 3b / 3c (total_matched == k - 2, rem_matched < k - 2): {unm1, unm2} take {fi, fj}, extra takes F_unm.
                if i == unm1:
                    need_unm = r2_reach[j]
                elif j == unm1:
                    need_unm = r2_reach[i]
                elif i == unm2:
                    need_unm = r1_reach[j]
                elif j == unm2:
                    need_unm = r1_reach[i]
                else:
                    need_unm = pair_sat[i, j]
                if need_unm:
                    for f in range(f_count):
                        if extra[f] and reach_unm[f]:
                            is_sat = True
                            break
            if is_sat:
                certified[m] = True
                whole = best + code_sums[m]
                band = whole + DESCRIPTION_TIE * max(1.0, abs(whole))
                chosen = 0
                for size in range(top + 1):
                    if sums[size] + dictionary[rows - size] + code_sums[m] <= band:
                        chosen = size
                free[m] = rows - chosen
                code[m] = sums[chosen]
    return certified, free, code, lower


def _shortest_description(codes, rows: int, ceiling: float, row_code_sum: float) -> tuple[int, float]:
    """(free rows, whole description in nats) of the shortest description from the minimum transformed claim costs
    ``codes[m]`` of every claimed-row count m = 0..len(codes) - 1 of a ``rows``-row panel whose rows' own codes sum
    to ``row_code_sum``: the rule of ContextFounders._description (descriptions within DESCRIPTION_TIE relative of
    the shortest prefer more claims)."""
    dictionary = _free_dictionary(rows, ceiling)
    totals = [float(code + dictionary[rows - m] + row_code_sum) for m, code in enumerate(codes)]
    best = min(totals)
    m = max(size for size, total in enumerate(totals) if total <= best + DESCRIPTION_TIE * max(1.0, abs(best)))
    return rows - m, totals[m]


class ContextScreen:
    """One search round's incumbent panel and context: exact shortest descriptions of every one-row deletion and
    one-row addition of the panel from a single matching pass.

    ``drop(j)`` and ``add(row)`` return (free rows, edit code), the values ContextFounders.claims gives for the panel
    without row j or with ``row`` appended, in O(K) and O(F K) after the O(min(F, K)(F + K)^2) construction.
    Values agree with a fresh matching up to rounding of the summation order (exchange costs use potentials).
    ``merge_batch`` gives the merge screen's certificates, optimistic lower bounds and exact codes, and
    ``pair_drop_minima_lower`` the lower bound of a merge whose consensus equals a third row."""

    def __init__(self, panel: NDArray[np.int64], context: ContextFounders) -> None:
        self.context = context
        self.panel = np.asarray(panel, dtype=np.int64)
        self.rows, self.length = self.panel.shape
        distance = context._columns(self.panel)
        f_count = len(context)
        cost = np.empty((f_count, self.rows))
        for f in range(f_count):
            cost[f] = _edit_codes(int(context.n_called[f]))[np.asarray(distance[f], dtype=np.int64)]
        # Transformed claim costs (ContextFounders): edit code - the row's own code + the block's ceiling.
        self.row_codes = row_code(self.panel, context.site_frequency)
        self.row_code_sum = float(math.fsum(self.row_codes.tolist()))
        cost += (context.ceiling - self.row_codes)[None, :]
        self.cost = cost
        (
            self.totals,
            self.drop_delta,
            self.add_rho,
            self.add_sigma,
        ) = _matching_sensitivities(np.ascontiguousarray(cost))
        self.steps = len(self.totals) - 1

    def row_costs(self, row: NDArray[np.int64]) -> NDArray[np.float64]:
        """Edit codes of every context founder claiming ``row`` (float64[F]): the same table entries
        (_edit_codes(n_f)[d]) as the matching's cost matrix, gathered from one padded table."""
        distance = self.context._columns(np.asarray(row, dtype=np.int64)[None, :])[:, 0]
        if not hasattr(self, "_code_table"):
            n_called = np.asarray(self.context.n_called, dtype=np.int64)
            table = np.zeros((len(n_called), int(n_called.max(initial=0)) + 1))
            for f, n in enumerate(n_called):
                table[f, : n + 1] = _edit_codes(int(n))
            self._code_table = table
        return self._code_table[np.arange(len(distance)), np.asarray(distance, dtype=np.int64)]

    def drop(self, j: int) -> tuple[int, float]:
        """(free rows, description in nats) of the panel without row j."""
        rows = self.rows - 1
        top = min(len(self.context), rows)
        codes = [float(self.totals[m] + self.drop_delta[m, j]) for m in range(top + 1)]
        return _shortest_description(codes, rows, self.context.ceiling, self.row_code_sum - float(self.row_codes[j]))

    def _minimum_structure(self):
        """Each incumbent row's minimum edit code and minimum-cost founders, and a maximum matching of that graph."""
        if not hasattr(self, "_row_minimum"):
            cost = self.cost
            self._row_minimum = cost.min(axis=0) if len(cost) else np.zeros(self.rows)
            self._sorted_min_order = np.argsort(self._row_minimum, kind="stable")
            self._sorted_min_values = self._row_minimum[self._sorted_min_order]
            self._minimum_edges = np.ascontiguousarray((cost == self._row_minimum[None, :]).T)
            match_row = np.full(self.rows, -1, dtype=np.int64)
            match_f = np.full(len(cost), -1, dtype=np.int64)
            for r in range(self.rows):  # Kuhn on the incumbent once per round, O(K^2 F)
                self._augment(r, match_row, match_f)
            self._match_row, self._match_f = match_row, match_f
        return self._row_minimum, self._minimum_edges

    def _augment(self, start, match_row, match_f):
        seen = np.zeros(len(match_f), dtype=bool)

        def visit(r):
            for f in np.flatnonzero(self._minimum_edges[r]):
                if not seen[f]:
                    seen[f] = True
                    if match_f[f] < 0 or visit(int(match_f[f])):
                        match_f[f] = r
                        match_row[r] = f
                        return True
            return False

        visit(start)

    def _incumbent_optimal_matching(self) -> tuple[NDArray[np.int64], NDArray[np.int64], float, int]:
        """Cache a deterministic optimal matching of the incumbent panel for O(F) conservative upper bounds (D04-32)."""
        cached = getattr(self, "_inc_opt_match", None)
        if cached is not None:
            return cached
        f_count = len(self.context)
        if f_count == 0 or self.rows == 0:
            res = (
                np.full(self.rows, -1, dtype=np.int64),
                np.full(f_count, -1, dtype=np.int64),
                0.0,
                0,
            )
            self._inc_opt_match = res
            return res
        # Order founders canonically by (n_called, sorted costs) so the matching is founder-order invariant.
        f_order = sorted(
            range(f_count),
            key=lambda f: (int(self.context.n_called[f]), tuple(sorted(float(v) for v in self.cost[f]))),
        )
        ordered_cost = np.ascontiguousarray(self.cost[f_order], dtype=np.float64)
        sizes = matching_costs(ordered_cost)
        free, _ = _shortest_description(
            [code for code, _ in sizes], self.rows, self.context.ceiling, self.row_code_sum
        )
        m_opt = self.rows - free
        opt_total, ord_assign = sizes[m_opt]
        match_r = np.full(self.rows, -1, dtype=np.int64)
        match_f = np.full(f_count, -1, dtype=np.int64)
        for pos_f, r in enumerate(ord_assign):
            if r >= 0:
                orig_f = f_order[pos_f]
                match_f[orig_f] = int(r)
                match_r[int(r)] = orig_f
        res = (match_r, match_f, float(opt_total), int(m_opt))
        self._inc_opt_match = res
        return res

    def merge_upper_bound(
        self,
        i: int,
        j: int,
        new_row_cost: NDArray[np.float64],
        new_code_sum: float,
    ) -> float:
        """Conservative feasible-matching upper bound on the shortest description of a K-1 merge (D04-32).

        Constructed in O(F) from the incumbent optimal matching with edges incident to ``i`` and ``j`` removed
        plus the best still-unmatched founder for the merged row (and compared with the all-free matching),
        guaranteeing ``exact_desc <= merge_upper_bound`` so unsolved merges never receive an optimistic bonus.
        """
        rows = self.rows - 1
        dictionary = _free_dictionary(rows, self.context.ceiling)
        best = float(dictionary[rows]) + float(new_code_sum)
        match_r, match_f, opt_total, m_opt = self._incumbent_optimal_matching()
        if m_opt > 0:
            c_rem = opt_total
            m_rem = m_opt
            fi = int(match_r[i])
            fj = int(match_r[j])
            if fi >= 0:
                c_rem -= float(self.cost[fi, i])
                m_rem -= 1
            if fj >= 0 and fj != fi:
                c_rem -= float(self.cost[fj, j])
                m_rem -= 1
            cand0 = c_rem + float(dictionary[rows - m_rem]) + float(new_code_sum)
            if cand0 < best:
                best = cand0
            if m_rem < rows and len(new_row_cost) > 0:
                min_f = math.inf
                for f in range(len(new_row_cost)):
                    if match_f[f] < 0 or f == fi or f == fj:
                        v = float(new_row_cost[f])
                        if v < min_f:
                            min_f = v
                if math.isfinite(min_f):
                    cand1 = c_rem + min_f + float(dictionary[rows - (m_rem + 1)]) + float(new_code_sum)
                    if cand1 < best:
                        best = cand1
        elif len(new_row_cost) > 0 and rows >= 1:
            min_f = float(np.min(new_row_cost))
            if math.isfinite(min_f):
                cand1 = min_f + float(dictionary[rows - 1]) + float(new_code_sum)
                if cand1 < best:
                    best = cand1
        return float(best)

    def pair_drop_upper_bound(self, i: int, j: int) -> float:
        """Conservative feasible-matching upper bound on the shortest description of a K-2 pair drop (D04-32)."""
        rows = self.rows - 2
        kept_codes = self.row_code_sum - float(self.row_codes[i]) - float(self.row_codes[j])
        if rows <= 0:
            return 0.0
        dictionary = _free_dictionary(rows, self.context.ceiling)
        best = float(dictionary[rows]) + kept_codes
        match_r, _match_f, opt_total, m_opt = self._incumbent_optimal_matching()
        if m_opt > 0:
            c_rem = opt_total
            m_rem = m_opt
            fi = int(match_r[i])
            fj = int(match_r[j])
            if fi >= 0:
                c_rem -= float(self.cost[fi, i])
                m_rem -= 1
            if fj >= 0 and fj != fi:
                c_rem -= float(self.cost[fj, j])
                m_rem -= 1
            cand = c_rem + float(dictionary[rows - m_rem]) + kept_codes
            if cand < best:
                best = cand
        return float(best)

    def pair_drop_minima_lower(self, i: int, j: int) -> float:
        """A lower bound of the shortest description length (edit code plus dictionary term) of a merge whose
        consensus equals a third row (the panel loses rows i and j and gains none: K - 2 rows): any m claimed rows
        cost at least the sum of the m smallest row minima. O(K) from the pre-sorted row minima."""
        self._minimum_structure()
        order = self._sorted_min_order
        values = self._sorted_min_values[(order != i) & (order != j)]
        rows = self.rows - 2
        top = min(len(self.context), rows)
        sums = np.concatenate([[0.0], np.cumsum(values[:top])])
        dictionary = _free_dictionary(rows, self.context.ceiling)
        kept_codes = self.row_code_sum - float(self.row_codes[i]) - float(self.row_codes[j])
        return min(float(sums[m]) + float(dictionary[rows - m]) for m in range(top + 1)) + kept_codes

    def _blas_context(self) -> tuple[NDArray[np.float32] | NDArray[np.float64], NDArray[np.int64], np.dtype]:
        """Cached signed called-allele matrix ``W^T [L, F]`` and ALT base counts ``b [F]`` for exact BLAS Hamming
        distances: for binary rows ``R in {0, 1}^{M x L}``, ``d(r, f) = b[f] + (R @ W^T)[r, f]``."""
        if not hasattr(self, "_blas_ctx"):
            context = self.context
            dtype = np.float32 if self.length <= 8_000_000 else np.float64
            w_t = np.ascontiguousarray(
                np.where(context.called, np.where(context.founders == 1, -1.0, 1.0), 0.0).T,
                dtype=dtype,
            )
            base = ((context.founders == 1) & context.called).sum(axis=1, dtype=np.int64)
            self._blas_ctx = (w_t, base, np.dtype(dtype))
        return self._blas_ctx

    def _masked_distances(self, rows_new: NDArray[np.int64]) -> NDArray[np.int64]:
        """Exact [M, F] Hamming distances against called context sites without 3D boolean temporaries."""
        m_count, length = rows_new.shape
        context = self.context
        f_count = len(context)
        if m_count == 0 or f_count == 0 or length == 0:
            return np.zeros((m_count, f_count), dtype=np.int64)
        out = np.empty((m_count, f_count), dtype=np.int64)
        if int(rows_new.min()) >= 0 and int(rows_new.max()) <= 1:
            w_t, base, dtype = self._blas_context()
            chunk = max(1, min(m_count, (256 * 1024) // max(1, length * dtype.itemsize)))
            for start in range(0, m_count, chunk):
                stop = min(m_count, start + chunk)
                prod = rows_new[start:stop].astype(dtype, copy=False) @ w_t
                out[start:stop] = np.rint(prod).astype(np.int64) + base[None, :]
            return out
        chunk = max(1, min(m_count, (256 * 1024) // max(1, f_count * length)))
        for start in range(0, m_count, chunk):
            stop = min(m_count, start + chunk)
            out[start:stop] = (
                (context.founders[None, :, :] != rows_new[start:stop, None, :]) & context.called[None, :, :]
            ).sum(axis=2)
        return out

    def merge_batch(self, rows_new: NDArray[np.int64], first: NDArray[np.int64], second: NDArray[np.int64]):
        """Compiled batch over merges (rows first[m], second[m] replaced by rows_new[m]): founder codes of the new rows
        (bit-packed chunked distance pass), the certificate results and lower bounds, and a function solving the exact
        codes of chosen merges. Returns (row_cost [M, F], certified, free, code, lower, solve): ``free`` the merged
        panel's free rows and ``code`` its description in nats where certified, ``lower`` a lower bound of that
        description; solve(which) returns (free rows, descriptions)."""
        context = self.context
        new = np.asarray(rows_new, dtype=np.int64)
        distance = self._masked_distances(new)
        if not hasattr(self, "_code_table"):
            self.row_costs(self.panel[0])
        new_codes = row_code(new, context.site_frequency)
        row_cost = np.ascontiguousarray(
            self._code_table[np.arange(len(context))[None, :], distance] + (context.ceiling - new_codes)[:, None]
        )
        rows = self.rows - 1
        top = min(len(context), rows)
        dictionary = np.ascontiguousarray(_free_dictionary(rows, context.ceiling))

        minimum, edges = self._minimum_structure()
        first = np.ascontiguousarray(first, dtype=np.int64)
        second = np.ascontiguousarray(second, dtype=np.int64)
        # each merged panel's rows' own codes: the incumbent's, without the two merged rows, with the new row
        code_sums = np.ascontiguousarray(
            self.row_code_sum - self.row_codes[first] - self.row_codes[second] + new_codes, dtype=np.float64
        )
        certified, free, code, lower = _merge_certificates(
            edges,
            self._match_row,
            self._match_f,
            np.ascontiguousarray(minimum, dtype=np.float64),
            row_cost,
            first,
            second,
            dictionary,
            top,
            code_sums,
        )

        description = code + dictionary[free] + code_sums
        lower = lower + code_sums

        def solve(which):
            which = np.ascontiguousarray(which, dtype=np.int64)
            got_free, got_code = _merge_codes_exact(
                np.ascontiguousarray(self.cost), row_cost, first, second, which, dictionary, code_sums
            )
            return got_free, got_code + dictionary[got_free] + code_sums[which]

        return row_cost, certified, free, description, lower, solve

    def add(self, row: NDArray[np.int64]) -> tuple[int, float]:
        """(free rows, description in nats) of the panel with ``row`` appended."""
        rows = self.rows + 1
        top = min(len(self.context), rows)
        new_code = float(row_code(np.asarray(row, dtype=np.int64)[None, :], self.context.site_frequency)[0])
        cost = self.row_costs(row) + (self.context.ceiling - new_code)
        codes = []
        for m in range(top + 1):
            if m <= self.steps:
                exchange = float(np.min(self.add_rho[m] + cost)) if len(cost) else np.inf
                codes.append(float(self.totals[m] + min(0.0, exchange)))
            else:
                codes.append(float(self.totals[self.steps] + np.min(self.add_sigma + cost)))
        return _shortest_description(codes, rows, self.context.ceiling, self.row_code_sum + new_code)


def coded_regularizer(
    panel: NDArray[np.int64],
    frequencies: NDArray[np.float64],
    context: ContextFounders | None,
    site_frequency: NDArray[np.float64] | None = None,
) -> float:
    """The regularizer with context coding (every row free without a context). ``site_frequency``: the block's
    cohort ALT frequencies for the context-free code (a context carries its own)."""
    if context is None:
        return regularizer(panel, frequencies, site_frequency=site_frequency)
    return regularizer(panel, frequencies, context.claims(panel)[2])


def selection_objective(fit: PathFit, context: ContextFounders | None) -> float:
    """A fit's selection objective: its own objective without a context, else its log
    likelihood plus the context-coded regularizer."""
    if context is None:
        return fit.objective
    return fit.log_likelihood + coded_regularizer(fit.panel, fit.frequencies, context)
