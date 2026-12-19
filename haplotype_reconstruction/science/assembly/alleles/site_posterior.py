"""Shared founder-allele posterior at one site, without 2**m enumeration.

At one site the m free founder alleles b in {0, 1}^m are shared by every
sample. Each informative sample n contributes a positive quadratic
Q_n(b) = c_n + sum_i u_ni b_i + sum_{i<j} v_nij b_i b_j (its pair weights times
its genotype evidence, built with ``polynomials.add_dosage_term``). With
linear log-prior coefficients a (log prior odds; zero for a uniform prior),

    p(b) proportional to exp(a . b) * prod_n Q_n(b).

m <= MAX_EXACT_BITS: every configuration is enumerated. Above that, the unified
uncertain-core pipeline (Steps A-D in ``_compact_core_support_full``, shared by
unguarded and cancellation-guarded paths) runs:
1. Step A: exact 0/1-swap-invariant zero-evidence bit factorization.
2. Mode & Step B: damped loopy BP (with O(N m^2) 2D prefix/suffix LSE log-space
   fallback on guarded samples), steepest single/pair-flip ascent from the BP
   start and its complement, then per-component complement search on the
   0/1-swap-invariant non-monotone saddle interaction graph (size >= 2 at both
   0.05 and 1.5 nats, preventing HOM bridge samples from merging disconnected
   HET cliques; A15-04).
3. Step C: core cube (<= MAX_EXACT_BITS) or recentred sparse Hamming ball with
   core refresh (capped at _MAX_CORE_REFRESHES).
4. Step D: carrier-mass + barrier multimodal gating. In ``site_release_marginals``,
   when ``METHOD_CORE_BALL`` has multiple qualifying core basins within
   ``multimodal_nats`` (e.g., tied size-2 HET pairs, A37-08), marginals and
   outer-shell weights are computed over the exact deduplicated union of
   radius-R balls around all qualifying centres for exact 0/1-swap symmetry.

Owns the exact/core posterior kernels and named diagnostic indices (U09-U10).
Must not read environment, storage, clocks or execution policy.
Method: docs/methods/assembly.md#founder-allele-posteriors.
"""

from __future__ import annotations

import math

import numpy as np

from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.numerics import log_add as _lse2

from .parameters import (
    FEEDBACK_UNIFORM_TOLERANCE,
    MAX_EXACT_BITS,
    POLYNOMIAL_CANCELLATION,
    SITE_ASCENT_BACKSTOP,
    SITE_BALL_CONFIGURATIONS,
    SITE_BALL_MINIMUM_RADIUS,
    SITE_BP_DAMPING,
    SITE_BP_ITERATIONS,
    SITE_BP_TOLERANCE,
    SITE_CERTAIN_NATS,
    SITE_HALF_BAND,
    SITE_IMPROVEMENT,
    SITE_RECENTRE_BACKSTOP,
    SITE_SHELL_GUARD,
    TINY_LIKELIHOOD,
    SitePosteriorParameters,
)
from .polynomials import add_dosage_term, quadratic_values

# Support of a site's posterior.
METHOD_CUBE = 0  # all m <= MAX_EXACT_BITS bits enumerated
METHOD_CORE_CUBE = 1  # certain founders at the mode, core of <= MAX_EXACT_BITS enumerated
METHOD_CORE_BALL = 2  # certain founders at the mode, Hamming ball over a larger core

# Columns of the per-site integer diagnostics.
INFO_METHOD = 0
INFO_CORE = 1  # core size; -1 for METHOD_CUBE
INFO_RADIUS = 2  # ball radius; 0 otherwise
INFO_BP_NONCONVERGED = 3
INFO_ASCENT_STEPS = 4
INFO_ASCENT_BACKSTOP = 5
INFO_RECENTRES = 6
INFO_RECENTRE_BACKSTOP = 7
INFO_COMPLEMENT_MODE = 8  # the complement start reached the better optimum
INFO_MULTIMODAL = 9  # uncovered carried barrier multimodal basin: no release
INFO_FIELDS = 10

_TINY = TINY_LIKELIHOOD
_LOG_TINY = math.log(_TINY)
_MIN_MULTIMODAL_MASS = 0.25
# Minimum non-monotone saddle weight (nats) connecting active founders in Step B component search (A15-04).
_COMPONENT_INTERACTION_NATS = 0.05
_STRONG_COMPONENT_INTERACTION_NATS = 1.5
_MAX_CORE_REFRESHES = 2
# Maximum deduplicated multi-centre balls in METHOD_CORE_BALL symmetric union (covers up to 2^3 tied pairs; A37-08).
_MAX_BALL_CENTERS = 8
# O(1) caps keeping guarded positive evaluation O(m^2) per sample without building tables on tiny/sparse hits.
_SPARSE_POS_LIMIT = 8
_DENSE_TABLE_HITS = 4

# Positions in the kernels' settings vector (``settings()``).
SETTING_EXACT_BITS = 0
SETTING_CERTAIN_NATS = 1
SETTING_BALL_CONFIGURATIONS = 2
SETTING_BALL_MINIMUM_RADIUS = 3
SETTING_SHELL_GUARD = 4
SETTING_BP_DAMPING = 5
SETTING_BP_TOLERANCE = 6
SETTING_BP_ITERATIONS = 7
SETTING_ASCENT_BACKSTOP = 8
SETTING_RECENTRE_BACKSTOP = 9
SETTING_IMPROVEMENT = 10
SETTING_HALF_BAND = 11
SETTING_REVERSE = 12  # 1.0 under the explicitly supplied reverse policy
SETTING_MULTIMODAL_NATS = 13

# Shared DSL fragments for overload declarations.
_FB = ("f64[2]:A, b[1]:A, f64[3], f64[2]:A", "f64[2], b[1], f64[3], f64[2]")
_CORE = "f64[1], f64[3], f64[4], f64[1], b[1], b[1], b"
_GUARD = "f64[1], f64[3], f64[4], f64[1], b[1]"
_FAC = "f64[3], f64[2]"


def _fb(tail: str = "") -> tuple[str, ...]:
    return tuple(f"{head}, {tail}" if tail else head for head in _FB)


def settings(parameters: SitePosteriorParameters | None = None, *, reverse: bool = False) -> np.ndarray:
    """Build float64[14] kernel settings from explicit parameters and convention."""
    return (SitePosteriorParameters() if parameters is None else parameters).vector(reverse)


@kernel(overloads="f64", cache=True, inline="always", nogil=True)
def _logistic(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    value = math.exp(x)
    return value / (1.0 + value)


@kernel(overloads="f64", cache=True, inline="always", nogil=True)
def _log_sigmoid(x):
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


@kernel(overloads="f64*3", cache=True, inline="always", nogil=True)
def _lse_acc(m, s, term):
    if term == -np.inf:
        return m, s
    if m == -np.inf:
        return term, 1.0
    if term > m:
        return term, s * math.exp(m - term) + 1.0
    return m, s + math.exp(term - m)


@kernel(overloads="f64*7", cache=True, inline="always", nogil=True)
def _log_pair_ev(lpj, lqj, lpk, lqk, lp0, lp1, lp2):
    """Exact log expectation of a dosage pair factor under independent Bernoulli log-beliefs."""
    t0 = lqj + lqk + lp0
    t1 = lqj + lpk + lp1
    t2 = lpj + lqk + lp1
    t3 = lpj + lpk + lp2
    mx = max(max(t0, t1), max(t2, t3))
    if mx == -np.inf:
        return -np.inf
    return mx + math.log(math.exp(t0 - mx) + math.exp(t1 - mx) + math.exp(t2 - mx) + math.exp(t3 - mx))


@kernel(overloads="f64*9", cache=True, inline="always", nogil=True)
def _accum_log_pair_msg(lp0, lp1, lp2, lp_o, lq_o, m0, s0, m1, s1):
    """Accumulate one incident pair factor's log-sum-exp contributions for bit ``i = 0`` and ``i = 1``."""
    if lp0 > -np.inf:
        m0, s0 = _lse_acc(m0, s0, lq_o + lp0)
    if lp1 > -np.inf:
        m0, s0 = _lse_acc(m0, s0, lp_o + lp1)
        m1, s1 = _lse_acc(m1, s1, lq_o + lp1)
    if lp2 > -np.inf:
        m1, s1 = _lse_acc(m1, s1, lp_o + lp2)
    return m0, s0, m1, s1


@kernel(overloads="", cache=True, inline="always", nogil=True)
def _empty_guard():
    """Empty placeholder guard arrays for unguarded calls to unified ``*_core`` kernels."""
    return np.empty(0), np.empty((0, 0, 0)), np.empty((0, 0, 0, 0)), np.empty(0)


@kernel(overloads="f64*4", cache=True, inline="always", nogil=True)
def _saddle_weight(l00, l10, l01, l11):
    """Per-sample 0/1-swap- and flip-invariant non-monotone saddle weight (A15-04).

    Equals 0.0 on every monotone/HOM bridge (including high-depth outlier-floor HOMs whose raw Hessian
    is positive) and equals ``|Hessian|`` on every symmetric satisfied or unsatisfied HET sample."""
    ms = l00 if l00 <= l11 else l11
    mx_s = l11 if l00 <= l11 else l00
    md = l10 if l10 <= l01 else l01
    mx_d = l01 if l10 <= l01 else l10
    ws = 2.0 * ms - mx_s - mx_d
    wd = 2.0 * md - mx_d - mx_s
    return (2.0 * ws if ws > 0.0 else 0.0) + (2.0 * wd if wd > 0.0 else 0.0)


@kernel(overloads="f64[1]:A|f64[1], f64[1]", cache=True, nogil=True)
def _feedback_evidence(gl, e):
    """e = gl / sum(gl) (in place); False when the sample is uninformative (no mass or flat evidence)."""
    total = gl.sum()
    if total <= 0:
        return False
    for genotype in range(3):
        e[genotype] = gl[genotype] / total
    return not np.max(e) - np.min(e) < FEEDBACK_UNIFORM_TOLERANCE


@kernel(overloads="f64[1], f64[2], f64, f64, i8[1], i64[1], f64[1], f64[2]", cache=True, nogil=True)
def _feedback_quadratic(e, w, q0, q2, fixed, bit_index, unary, coupling):
    """One sample's quadratic over the K founder alleles with a background state."""
    k = len(unary)
    q1 = max(0.0, 1.0 - q0 - q2)
    q = q2 + 0.5 * q1
    constant = w[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2])
    f0 = (1.0 - q) * e[0] + q * e[1]
    f1 = (1.0 - q) * e[1] + q * e[2]
    for i in range(k):
        mass = w[i, k] + w[k, i]
        constant += mass * f0
        unary[i] += mass * (f1 - f0)
        for j in range(i, k):
            mass = w[i, j] if i == j else w[i, j] + w[j, i]
            constant = add_dosage_term(constant, unary, coupling, i, j, fixed, bit_index, mass * e[0], mass * e[1], mass * e[2])
    return constant


@kernel(overloads="f64[2], i64, f64[1], f64[1], f64", cache=True, nogil=True)
def _carrier_support(w, k, support, carried_mass, half_band):
    """Carrier support of each founder from one sample's pair weights (in place)."""
    inside = 0
    for i in range(k):
        carried = w[i, :].sum() + w[:, i].sum() - w[i, i]
        carried_mass[i] += carried
        if carried > 0.5 + half_band:
            support[i] += 1.0
        elif carried >= 0.5 - half_band:
            inside += 1
    return inside


@kernel(overloads=_fb("f64"), cache=True, nogil=True)
def _exact_feedback(gl, observed, weights, cohort, half_band):
    """Exact 2**K posterior marginals for K <= MAX_EXACT_BITS."""
    n, s, _ = weights.shape
    k = s - 1
    count = 1 << k
    fixed = np.zeros(k, np.int8)
    bit_index = np.arange(k)
    log_joint = np.zeros(count)
    support = np.zeros(k)
    carried_mass = np.zeros(k)
    e = np.empty(3)
    inside = 0
    for sample in range(n):
        if not observed[sample] or not _feedback_evidence(gl[sample], e):
            continue
        w = weights[sample]
        unary = np.zeros(k)
        coupling = np.zeros((k, k))
        q0, q2 = cohort[sample, 0], cohort[sample, 1]
        constant = _feedback_quadratic(e, w, q0, q2, fixed, bit_index, unary, coupling)
        inside += _carrier_support(w, k, support, carried_mass, half_band)
        values = quadratic_values(constant, unary, coupling)
        w_sum = 0.0
        for i in range(s):
            for j in range(s):
                w_sum += w[i, j]
        scale = max(e[0], e[1], e[2]) * w_sum
        for code in range(count):
            value = values[code]
            if value < POLYNOMIAL_CANCELLATION * scale:
                q1 = max(0.0, 1.0 - q0 - q2)
                q_bg = q2 + 0.5 * q1
                value = w[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2])
                for i in range(k):
                    bi = (code >> i) & 1
                    mass = w[i, k] + w[k, i]
                    value += mass * ((1.0 - q_bg) * e[bi] + q_bg * e[bi + 1])
                    for j in range(i, k):
                        bj = (code >> j) & 1
                        mass = w[i, j] if i == j else w[i, j] + w[j, i]
                        value += mass * e[bi + bj]
            log_joint[code] += np.log(max(value, _TINY))
    probabilities = np.exp(log_joint - log_joint.max())
    probabilities /= probabilities.sum()
    q = np.zeros(k)
    for code in range(count):
        for i in range(k):
            if (code >> i) & 1:
                q[i] += probabilities[code]
    for i in range(k):
        q[i] = min(1.0, max(0.0, q[i]))
    return q, support, carried_mass, probabilities, inside


@kernel(overloads=_fb("f64"), cache=True, nogil=True)
def _feedback_quadratics_and_guard(gl, observed, weights, cohort, half_band):
    """Single-pass per-sample quadratics, carrier support, and per-sample cancellation guard mask (A15-13)."""
    n, s, _ = weights.shape
    k = s - 1
    fixed = np.zeros(k, np.int8)
    bit_index = np.arange(k)
    constants = np.zeros(n)
    unaries = np.zeros((n, k))
    couplings = np.zeros((n, k, k))
    use = np.zeros(n, np.bool_)
    sample_guarded = np.zeros(n, np.bool_)
    any_guarded = False
    support = np.zeros(k)
    carried_mass = np.zeros(k)
    e = np.empty(3)
    inside = 0
    for sample in range(n):
        if not observed[sample] or not _feedback_evidence(gl[sample], e):
            continue
        use[sample] = True
        lo = min(e[0], e[1], e[2])
        hi = max(e[0], e[1], e[2])
        if lo < POLYNOMIAL_CANCELLATION * hi:
            sample_guarded[sample] = True
            any_guarded = True
        w = weights[sample]
        constants[sample] = _feedback_quadratic(e, w, cohort[sample, 0], cohort[sample, 1], fixed, bit_index, unaries[sample], couplings[sample])
        inside += _carrier_support(w, k, support, carried_mass, half_band)
    return constants, unaries, couplings, use, sample_guarded, any_guarded, support, carried_mass, inside


def _feedback_quadratics(gl, observed, weights, cohort, half_band):
    """Per-sample quadratics, carrier count and mass, and carrier decisions inside half_band."""
    constants, unaries, couplings, use, _, _, support, carried_mass, inside = _feedback_quadratics_and_guard(
        gl, observed, weights, cohort, half_band
    )
    return constants, unaries, couplings, use, support, carried_mass, inside


@kernel(overloads="f64[2], f64[1], i64, f64[3]", cache=True, inline="always", nogil=True)
def _fill_pos_pair_sample(w, e_s, k, p_s):
    """Fill strict upper-triangular non-negative pairwise terms ``p_s[i, j, c] = (w[i, j] + w[j, i]) * e_s[c]``."""
    e0, e1, e2 = e_s[0], e_s[1], e_s[2]
    for i in range(k):
        for j in range(i + 1, k):
            mass = w[i, j] + w[j, i]
            p_s[i, j, 0] = mass * e0
            p_s[i, j, 1] = mass * e1
            p_s[i, j, 2] = mass * e2


@kernel(overloads=_fb("b[1]"), cache=True, nogil=True)
def _feedback_positive_terms_factorized(gl, observed, weights, cohort, sample_mask):
    """Build exact non-negative ``(c0, u_pos, e_norm, scales)`` for ``sample_mask`` without materializing ``p_pos``.

    Consumers reconstruct the single-sample ``(k, k, 3)`` upper triangle on demand from shared ``weights[sample]``
    and ``e_norm[sample]`` only when a sample actually trips the cancellation guard (saves ``O(N * K^2)`` = 54 MB/thread).
    """
    n, s, _ = weights.shape
    k = s - 1
    c0 = np.zeros(n)
    u_pos = np.zeros((n, k, 2))
    e_norm = np.zeros((n, 3))
    scales = np.zeros(n)
    e = np.empty(3)
    for sample in range(n):
        if not sample_mask[sample] or not observed[sample] or not _feedback_evidence(gl[sample], e):
            continue
        e_norm[sample, 0] = e[0]
        e_norm[sample, 1] = e[1]
        e_norm[sample, 2] = e[2]
        w = weights[sample]
        hi = max(e[0], e[1], e[2])
        w_sum = 0.0
        for i in range(s):
            for j in range(s):
                w_sum += w[i, j]
        scales[sample] = hi * w_sum
        q0, q2 = cohort[sample, 0], cohort[sample, 1]
        q1 = max(0.0, 1.0 - q0 - q2)
        q_bg = q2 + 0.5 * q1
        c0[sample] = w[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2])
        f0 = (1.0 - q_bg) * e[0] + q_bg * e[1]
        f1 = (1.0 - q_bg) * e[1] + q_bg * e[2]
        for i in range(k):
            mass_bg = w[i, k] + w[k, i]
            u_pos[sample, i, 0] = mass_bg * f0 + w[i, i] * e[0]
            u_pos[sample, i, 1] = mass_bg * f1 + w[i, i] * e[2]
    return c0, u_pos, e_norm, scales


def _feedback_positive_terms_masked(gl, observed, weights, cohort, sample_mask):
    """Build exact non-negative (c0, u_pos, p_pos, scales) only for samples in ``sample_mask`` (A15-13)."""
    n, s, _ = weights.shape
    k = s - 1
    c0, u_pos, e_norm, scales = _feedback_positive_terms_factorized(gl, observed, weights, cohort, sample_mask)
    p_pos = np.zeros((n, k, k, 3), dtype=np.float64)
    if k >= 2:
        active = np.flatnonzero(scales > 0.0)
        if active.size:
            iu, ju = np.triu_indices(k, 1)
            w_act = weights[active]
            mass = w_act[:, iu, ju] + w_act[:, ju, iu]
            p_pos[active[:, None], iu[None, :], ju[None, :]] = mass[:, :, None] * e_norm[active, None, :]
    return c0, u_pos, p_pos, scales


def _feedback_positive_terms(gl, observed, weights, cohort):
    """Build exact non-negative (c0, u_pos, p_pos, scales) for all observed informative samples."""
    return _feedback_positive_terms_masked(gl, observed, weights, cohort, np.ones(len(observed), np.bool_))


@kernel(overloads="f64, f64[2], f64[3], i64[1]", cache=True, inline="always", nogil=True)
def _eval_positive(c0_s, u_s, p_s, b):
    """Exact non-negative sum Q_s(b) = c0 + sum_i U[i, b_i] + sum_{i<j} P[i, j, b_i + b_j] (zero subtraction)."""
    m = len(b)
    val = c0_s
    for i in range(m):
        bi = b[i]
        val += u_s[i, bi]
        for j in range(i + 1, m):
            val += p_s[i, j, bi + b[j]]
    return val


@kernel(overloads="f64[2], f64[3], i64[1]*3", cache=True, inline="always", nogil=True)
def _collect_pos_sparse(u_s, p_s, nz_u, nz_a, nz_b):
    """Collect nonzero unary and pair indices into preallocated buffers, returning (-1, -1) if total exceeds capacity."""
    m = u_s.shape[0]
    cap = min(len(nz_u), min(len(nz_a), len(nz_b)))
    nu = 0
    np_cnt = 0
    for i in range(m):
        if u_s[i, 0] > 0.0 or u_s[i, 1] > 0.0:
            if nu + np_cnt >= cap:
                return -1, -1
            nz_u[nu] = i
            nu += 1
        for j in range(i + 1, m):
            if p_s[i, j, 0] > 0.0 or p_s[i, j, 1] > 0.0 or p_s[i, j, 2] > 0.0:
                if nu + np_cnt >= cap:
                    return -1, -1
                nz_a[np_cnt] = i
                nz_b[np_cnt] = j
                np_cnt += 1
    return nu, np_cnt


@kernel(
    overloads="f64, f64[2], f64[3], i64[1], i64, i64[1], i64[1], i64, i64[1]",
    cache=True, inline="always", nogil=True,
)
def _eval_positive_sparse(c0_s, u_s, p_s, nz_u, nu, nz_a, nz_b, np_cnt, b):
    """Exact zero-subtraction Q_s(b) summing only nonzero unary and pair terms."""
    val = c0_s
    for t in range(nu):
        j = nz_u[t]
        val += u_s[j, b[j]]
    for t in range(np_cnt):
        a = nz_a[t]
        c = nz_b[t]
        val += p_s[a, c, b[a] + b[c]]
    return val


@kernel(overloads="f64, f64[2], f64[3], i8[1]|i64[1], f64[1], f64[2]*4", cache=True, nogil=True)
def _build_pos_flip_tables(c0_s, u_s, p_s, b, q_single, q_pair, m_mat, tmp, w1):
    """Exact zero-subtraction O(m^2) 6-region prefix/suffix tables for 0-, 1-, and 2-bit flips of b.

    Fills ``q_single[i] = Q(b^(i))`` and ``q_pair[i, j] = Q(b^(i, j))`` (``i < j``), returning ``Q(b)``.
    Removing ``i < j`` partitions ``{0..m-1} \\ {i, j}`` into ``[0, i)``, ``(i, j)``, ``(j, m)``; all six
    disjoint non-incident pair regions, unary ranges, and flipped-incident rows use addition only.
    ``w1`` is a scratch buffer of shape ``(4, m)`` holding ``(u_pre, u_suf, t_pre, t_suf)``.
    """
    m = len(b)
    u_total = 0.0
    for x in range(m):
        w1[0, x] = u_total
        u_total += u_s[x, b[x]]
    acc = 0.0
    for x in range(m - 1, -1, -1):
        w1[1, x] = acc
        acc += u_s[x, b[x]]

    for y in range(m):
        w1[2, y] = 0.0
    for x in range(m):
        bx = b[x]
        for y in range(x + 1, m):
            mv = p_s[x, y, bx + b[y]]
            m_mat[x, y] = mv
            w1[2, y] += mv
    t_total = 0.0
    for y in range(m):
        cs = w1[2, y]
        w1[2, y] = t_total
        t_total += cs

    acc = 0.0
    for x in range(m - 1, -1, -1):
        w1[3, x] = acc
        rs = 0.0
        for y in range(x + 1, m):
            rs += m_mat[x, y]
        acc += rs

    for i in range(m):
        bi_f = 1 - b[i]
        base_i = c0_s + w1[0, i] + u_s[i, bi_f] + w1[2, i]
        q_single[i] = base_i + w1[1, i] + w1[3, i]
        um = 0.0
        for j in range(i + 1, m):
            bj_f = 1 - b[j]
            q_pair[i, j] = base_i + um + w1[1, j] + u_s[j, bj_f] + w1[3, j] + p_s[i, j, bi_f + bj_f]
            um += u_s[j, b[j]]

    # 1. Prefix-suffix rectangle R_ps[i, j] = sum_{x < i, y > j} M[x, y] (0 <= i <= j < m).
    if m > 0:
        for j in range(m):
            tmp[0, j] = 0.0
        for i in range(1, m):
            tmp[i, m - 1] = 0.0
            rs = 0.0
            for j in range(m - 2, i - 1, -1):
                rs += m_mat[i - 1, j + 1]
                val = tmp[i - 1, j] + rs
                tmp[i, j] = val
                if j == i:
                    q_single[i] += val
                else:
                    q_pair[i, j] += val

    # 2. Middle triangle T_mid[i, j] = sum_{i < x < y < j} M[x, y] (0 <= i < j < m).
    for j in range(1, m):
        tmp[j - 1, j] = 0.0
        if j >= 2:
            tmp[j - 2, j] = 0.0
        cs = 0.0
        for i in range(j - 3, -1, -1):
            cs += m_mat[i + 1, j - 1]
            val = tmp[i, j - 1] + cs
            tmp[i, j] = val
            q_pair[i, j] += val

    # 3. Prefix-middle rectangle R_pm[i, j] = sum_{x < i, i < y < j} M[x, y] (0 <= i < j < m).
    if m >= 2:
        tmp[0, 1] = 0.0
    for y in range(1, m - 1):
        j = y + 1
        tmp[0, j] = 0.0
        tmp[y, j] = 0.0
        cs = 0.0
        for i in range(1, y):
            cs += m_mat[i - 1, y]
            val = tmp[i, y] + cs
            tmp[i, j] = val
            q_pair[i, j] += val

    # 4. Middle-suffix rectangle R_ms[i, j] = sum_{i < x < j, y > j} M[x, y] (0 <= i < j < m).
    if m >= 2:
        tmp[m - 2, m - 1] = 0.0
    for i in range(m - 3, -1, -1):
        x = i + 1
        tmp[i, m - 1] = 0.0
        tmp[i, x] = 0.0
        rs = 0.0
        for j in range(m - 2, x, -1):
            rs += m_mat[x, j + 1]
            val = tmp[x, j] + rs
            tmp[i, j] = val
            q_pair[i, j] += val

    # 5. Flipped-incident pairs sum_{y != i, y != j} P(i, y; 1 - b[i], b[y]) via prefix + suffix scans.
    for i in range(m):
        bi_f = 1 - b[i]
        acc = 0.0
        for y in range(i):
            q_pair[y, i] += acc
            acc += p_s[y, i, b[y] + bi_f]
        q_single[i] += acc
        for y in range(i + 1, m):
            q_pair[i, y] += acc
            acc += p_s[i, y, bi_f + b[y]]
        acc = 0.0
        for y in range(m - 1, i, -1):
            q_pair[i, y] += acc
            acc += p_s[i, y, bi_f + b[y]]
        q_single[i] += acc
        for y in range(i - 1, -1, -1):
            q_pair[y, i] += acc
            acc += p_s[y, i, b[y] + bi_f]

    return c0_s + u_total + t_total


@kernel(overloads="f64, f64[2], f64[3], i8[1]|i64[1], i64[1], b[1], f64[2], f64[3]", cache=True, nogil=True)
def _fold_positive_core(c0_s, u_s, p_s, b, core, inside, u_r, p_r):
    """Fold fixed non-core bits into a reduced c-variable non-negative quadratic (O(m^2), zero subtraction)."""
    m = len(b)
    c = len(core)
    c0_r = c0_s
    for i in range(m):
        if inside[i]:
            continue
        bi = b[i]
        c0_r += u_s[i, bi]
        for j in range(i + 1, m):
            if not inside[j]:
                c0_r += p_s[i, j, bi + b[j]]
    for t in range(c):
        i = core[t]
        u0 = u_s[i, 0]
        u1 = u_s[i, 1]
        for j in range(m):
            if inside[j]:
                continue
            bj = b[j]
            lo, hi = (i, j) if i < j else (j, i)
            u0 += p_s[lo, hi, bj]
            u1 += p_s[lo, hi, 1 + bj]
        u_r[t, 0] = u0
        u_r[t, 1] = u1
        for u in range(t + 1, c):
            j = core[u]
            lo, hi = (i, j) if i < j else (j, i)
            p_r[t, u, 0] = p_s[lo, hi, 0]
            p_r[t, u, 1] = p_s[lo, hi, 1]
            p_r[t, u, 2] = p_s[lo, hi, 2]
    return c0_r


@kernel(overloads="f64, f64[2], f64[3], f64[1]*3", cache=True, nogil=True)
def _positive_quadratic_values(c0_r, u_r, p_r, result, d0, d1):
    """Evaluate all 2**c assignments of a reduced non-negative quadratic in O(2**c) with zero subtraction."""
    c = u_r.shape[0]
    result[0] = c0_r
    for bit in range(c):
        width = 1 << bit
        d0[0] = u_r[bit, 0]
        d1[0] = u_r[bit, 1]
        for prev in range(bit):
            half = 1 << prev
            p0 = p_r[prev, bit, 0]
            p1 = p_r[prev, bit, 1]
            p2 = p_r[prev, bit, 2]
            for code in range(half):
                v0 = d0[code]
                v1 = d1[code]
                d0[code] = v0 + p0
                d0[half + code] = v0 + p1
                d1[code] = v1 + p1
                d1[half + code] = v1 + p2
        for code in range(width):
            rv = result[code]
            result[code] = rv + d0[code]
            result[width + code] = rv + d1[code]


@kernel(overloads=f"f64[1], f64[2], f64[3], {_CORE}, f64[1], f64[1], {_FAC}", cache=True, nogil=True)
def _loopy_bp_impl(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, settings, weights, e_norm):
    """Unified damped loopy BP with exact O(N m^2) 2D prefix/suffix LSE guarded fallback (A15-13, A15-15).

    Stores sparse pair indices only up to ``m`` per sample (``nz_pa/nz_pb`` are only read when ``n_sp <= m``,
    ``int32``) and reuses single-sample ``(m, m, 3)`` ``p_tmp`` and ``log_p_pair`` scratch (avoiding
    ``O(N * m^2)`` ``all_log_p`` and ``nz_pa/nz_pb`` per-thread buffers).
    """
    n, m = unaries.shape
    damping = settings[SETTING_BP_DAMPING]
    tolerance = settings[SETTING_BP_TOLERANCE]
    message = np.zeros((n, m))
    total = prior.copy()
    belief = np.empty(m)
    incoming = np.empty(m)
    field = np.empty(m)
    max_pairs = m * (m - 1) // 2
    use_fac = p_pos.shape[0] == 0 and e_norm.shape[0] > 0

    # Lazily populated per-sample metadata and single-sample log scratch (allocated only on first < guard hit).
    meta_ready = False
    sample_meta_ready = np.empty(0, np.bool_)
    sample_lin_ok = np.empty(0, np.bool_)
    nz_pa = np.empty((0, 0), np.int32)
    nz_pb = np.empty((0, 0), np.int32)
    nz_p_len = np.empty(0, np.int64)
    p_tmp = np.zeros((m, m, 3)) if (guarded and use_fac) else np.empty((0, 0, 0))
    q_bel = np.empty(0)
    eu_lin = np.empty(0)
    pref_ul = np.empty(0)
    suff_ul = np.empty(0)
    ep_lin = np.empty((0, 0))
    ep_sp = np.empty(0)
    tri_left_l = np.empty(0)
    tri_right_l = np.empty(0)
    row_suff_l = np.empty((0, 0))

    log_caches_ready = False
    log_u0 = np.empty(0)
    log_u1 = np.empty(0)
    log_p_pair = np.empty((0, 0, 0))
    log_p = np.empty(0)
    log_q = np.empty(0)
    log_eu = np.empty(0)
    pref_u = np.empty(0)
    suff_u = np.empty(0)
    log_ep = np.empty((0, 0))
    log_ep_sp = np.empty(0)
    tri_left = np.empty(0)
    tri_right = np.empty(0)
    row_suff = np.empty((0, 0))

    converged = False
    iterations = 0
    for iteration in range(int(settings[SETTING_BP_ITERATIONS])):
        iterations = iteration + 1
        largest = 0.0
        updated = prior.copy()
        for sample in range(n):
            if not use[sample]:
                continue
            # Freeze all incoming odds before overwriting any outgoing message.
            # The first cancellation can occur after an earlier bit was updated.
            for j in range(m):
                incoming[j] = total[j] - message[sample, j]
                belief[j] = _logistic(incoming[j])
            linear = 0.0
            for j in range(m):
                linear += unaries[sample, j] * belief[j]
            pairwise = 0.0
            for j in range(m):
                acc = 0.0
                for other in range(m):
                    if other != j:
                        acc += couplings[sample, j, other] * belief[other]
                field[j] = acc
                pairwise += 0.5 * acc * belief[j]
            use_g = guarded and sample_guarded[sample]
            guard = POLYNOMIAL_CANCELLATION * scales[sample] if use_g else -1.0
            have_iter_pos = False
            have_p_s = False
            use_lin_pos = False
            use_sparse = False
            n_sp = 0
            log_c0 = -np.inf
            for i in range(m):
                absent = constants[sample] + linear - unaries[sample, i] * belief[i] + (pairwise - belief[i] * field[i])
                present = absent + unaries[sample, i] + field[i]
                if use_g and (absent < guard or present < guard):
                    if not meta_ready:
                        sample_meta_ready = np.zeros(n, np.bool_)
                        sample_lin_ok = np.zeros(n, np.bool_)
                        nz_pa = np.empty((n, max(1, m)), np.int32)
                        nz_pb = np.empty((n, max(1, m)), np.int32)
                        nz_p_len = np.zeros(n, np.int64)
                        q_bel = np.empty(m)
                        eu_lin = np.empty(m)
                        pref_ul = np.empty(m + 1)
                        suff_ul = np.empty(m + 1)
                        ep_lin = np.empty((m, m))
                        ep_sp = np.empty(max(1, max_pairs))
                        tri_left_l = np.empty(m + 1)
                        tri_right_l = np.empty(m + 1)
                        row_suff_l = np.empty((m, m + 1))
                        meta_ready = True
                    if use_fac and not have_p_s:
                        _fill_pos_pair_sample(weights[sample], e_norm[sample], m, p_tmp)
                        have_p_s = True
                    p_s = p_tmp if use_fac else p_pos[sample]
                    if not sample_meta_ready[sample]:
                        min_pos = np.inf
                        c0_s = c0[sample]
                        if c0_s > 0.0 and c0_s < min_pos:
                            min_pos = c0_s
                        cnt_p = 0
                        for j in range(m):
                            u0 = u_pos[sample, j, 0]
                            u1 = u_pos[sample, j, 1]
                            if u0 > 0.0 and u0 < min_pos:
                                min_pos = u0
                            if u1 > 0.0 and u1 < min_pos:
                                min_pos = u1
                            for k in range(j + 1, m):
                                p0 = p_s[j, k, 0]
                                p1 = p_s[j, k, 1]
                                p2 = p_s[j, k, 2]
                                if p0 > 0.0 or p1 > 0.0 or p2 > 0.0:
                                    if p0 > 0.0 and p0 < min_pos:
                                        min_pos = p0
                                    if p1 > 0.0 and p1 < min_pos:
                                        min_pos = p1
                                    if p2 > 0.0 and p2 < min_pos:
                                        min_pos = p2
                                    if cnt_p < m:
                                        nz_pa[sample, cnt_p] = j
                                        nz_pb[sample, cnt_p] = k
                                    cnt_p += 1
                        nz_p_len[sample] = cnt_p
                        sample_lin_ok[sample] = (min_pos >= 1e-50) and (scales[sample] <= 1e100)
                        sample_meta_ready[sample] = True
                    if not have_iter_pos:
                        n_sp = nz_p_len[sample]
                        use_sparse = n_sp <= m
                        max_abs_x = 0.0
                        for j in range(m):
                            ax = abs(incoming[j])
                            if ax > max_abs_x:
                                max_abs_x = ax
                        use_lin_pos = sample_lin_ok[sample] and (max_abs_x <= 250.0)
                        if use_lin_pos:
                            # Exact non-negative linear O(m^2) path: zero subtraction, zero exp/log, proven no underflow.
                            pref_ul[0] = 0.0
                            for j in range(m):
                                qj = _logistic(-incoming[j])
                                q_bel[j] = qj
                                eu = qj * u_pos[sample, j, 0] + belief[j] * u_pos[sample, j, 1]
                                eu_lin[j] = eu
                                pref_ul[j + 1] = pref_ul[j] + eu
                            suff_ul[m] = 0.0
                            for j in range(m - 1, -1, -1):
                                suff_ul[j] = suff_ul[j + 1] + eu_lin[j]
                            if use_sparse:
                                for e in range(n_sp):
                                    ja = np.int64(nz_pa[sample, e])
                                    kb = np.int64(nz_pb[sample, e])
                                    pj, qj = belief[ja], q_bel[ja]
                                    pk, qk = belief[kb], q_bel[kb]
                                    ep_sp[e] = (
                                        (qj * qk) * p_s[ja, kb, 0]
                                        + (qj * pk + pj * qk) * p_s[ja, kb, 1]
                                        + (pj * pk) * p_s[ja, kb, 2]
                                    )
                            else:
                                for j in range(m):
                                    pj, qj = belief[j], q_bel[j]
                                    for k in range(j + 1, m):
                                        pk, qk = belief[k], q_bel[k]
                                        ep_lin[j, k] = (
                                            (qj * qk) * p_s[j, k, 0]
                                            + (qj * pk + pj * qk) * p_s[j, k, 1]
                                            + (pj * pk) * p_s[j, k, 2]
                                        )
                                tri_left_l[0] = 0.0
                                if m > 0:
                                    tri_left_l[1] = 0.0
                                for k in range(1, m):
                                    col_s = 0.0
                                    for j in range(k):
                                        col_s += ep_lin[j, k]
                                    tri_left_l[k + 1] = tri_left_l[k] + col_s
                                tri_right_l[m] = 0.0
                                if m > 0:
                                    tri_right_l[m - 1] = 0.0
                                for j in range(m - 2, -1, -1):
                                    r_acc = 0.0
                                    row_suff_l[j, m] = 0.0
                                    for k in range(m - 1, j, -1):
                                        r_acc += ep_lin[j, k]
                                        row_suff_l[j, k] = r_acc
                                    tri_right_l[j] = tri_right_l[j + 1] + r_acc
                        else:
                            # Exact log-space O(m^2) fallback for extreme |x| > 250 or tiny terms < 1e-50.
                            if not log_caches_ready:
                                log_u0 = np.empty(m)
                                log_u1 = np.empty(m)
                                log_p_pair = np.empty((m, m, 3))
                                log_p = np.empty(m)
                                log_q = np.empty(m)
                                log_eu = np.empty(m)
                                pref_u = np.empty(m + 1)
                                suff_u = np.empty(m + 1)
                                log_ep = np.empty((m, m))
                                log_ep_sp = np.empty(max(1, max_pairs))
                                tri_left = np.empty(m + 1)
                                tri_right = np.empty(m + 1)
                                row_suff = np.empty((m, m + 1))
                                log_caches_ready = True
                            c0_s = c0[sample]
                            log_c0 = math.log(c0_s) if c0_s > 0.0 else -np.inf
                            pref_u[0] = -np.inf
                            for j in range(m):
                                u0 = u_pos[sample, j, 0]
                                u1 = u_pos[sample, j, 1]
                                lu0 = math.log(u0) if u0 > 0.0 else -np.inf
                                lu1 = math.log(u1) if u1 > 0.0 else -np.inf
                                log_u0[j] = lu0
                                log_u1[j] = lu1
                                xj = incoming[j]
                                lpj = _log_sigmoid(xj)
                                lqj = _log_sigmoid(-xj)
                                log_p[j] = lpj
                                log_q[j] = lqj
                                eu = _lse2(lqj + lu0, lpj + lu1)
                                log_eu[j] = eu
                                pref_u[j + 1] = _lse2(pref_u[j], eu)
                            suff_u[m] = -np.inf
                            for j in range(m - 1, -1, -1):
                                suff_u[j] = _lse2(suff_u[j + 1], log_eu[j])
                            if use_sparse:
                                for e in range(n_sp):
                                    ja = np.int64(nz_pa[sample, e])
                                    kb = np.int64(nz_pb[sample, e])
                                    p0 = p_s[ja, kb, 0]
                                    p1 = p_s[ja, kb, 1]
                                    p2 = p_s[ja, kb, 2]
                                    lp0 = math.log(p0) if p0 > 0.0 else -np.inf
                                    lp1 = math.log(p1) if p1 > 0.0 else -np.inf
                                    lp2 = math.log(p2) if p2 > 0.0 else -np.inf
                                    log_p_pair[ja, kb, 0] = lp0
                                    log_p_pair[ja, kb, 1] = lp1
                                    log_p_pair[ja, kb, 2] = lp2
                                    log_ep_sp[e] = _log_pair_ev(log_p[ja], log_q[ja], log_p[kb], log_q[kb], lp0, lp1, lp2)
                            else:
                                for j in range(m):
                                    lpj, lqj = log_p[j], log_q[j]
                                    for k in range(j + 1, m):
                                        p0 = p_s[j, k, 0]
                                        p1 = p_s[j, k, 1]
                                        p2 = p_s[j, k, 2]
                                        lp0 = math.log(p0) if p0 > 0.0 else -np.inf
                                        lp1 = math.log(p1) if p1 > 0.0 else -np.inf
                                        lp2 = math.log(p2) if p2 > 0.0 else -np.inf
                                        log_p_pair[j, k, 0] = lp0
                                        log_p_pair[j, k, 1] = lp1
                                        log_p_pair[j, k, 2] = lp2
                                        log_ep[j, k] = _log_pair_ev(lpj, lqj, log_p[k], log_q[k], lp0, lp1, lp2)
                                tri_left[0] = -np.inf
                                if m > 0:
                                    tri_left[1] = -np.inf
                                for k in range(1, m):
                                    col_lse = -np.inf
                                    for j in range(k):
                                        col_lse = _lse2(col_lse, log_ep[j, k])
                                    tri_left[k + 1] = _lse2(tri_left[k], col_lse)
                                tri_right[m] = -np.inf
                                if m > 0:
                                    tri_right[m - 1] = -np.inf
                                for j in range(m - 2, -1, -1):
                                    r_acc = -np.inf
                                    row_suff[j, m] = -np.inf
                                    for k in range(m - 1, j, -1):
                                        r_acc = _lse2(r_acc, log_ep[j, k])
                                        row_suff[j, k] = r_acc
                                    tri_right[j] = _lse2(tri_right[j + 1], r_acc)
                        have_iter_pos = True

                    if use_lin_pos:
                        base_i = c0[sample] + pref_ul[i] + suff_ul[i + 1]
                        if use_sparse:
                            v0 = base_i + u_pos[sample, i, 0]
                            v1 = base_i + u_pos[sample, i, 1]
                            for e in range(n_sp):
                                ja = np.int64(nz_pa[sample, e])
                                kb = np.int64(nz_pb[sample, e])
                                if ja != i and kb != i:
                                    v0 += ep_sp[e]
                                    v1 += ep_sp[e]
                                else:
                                    other = kb if ja == i else ja
                                    v0 += q_bel[other] * p_s[ja, kb, 0] + belief[other] * p_s[ja, kb, 1]
                                    v1 += q_bel[other] * p_s[ja, kb, 1] + belief[other] * p_s[ja, kb, 2]
                        else:
                            rect_i = 0.0
                            if i + 1 < m:
                                for j in range(i):
                                    rect_i += row_suff_l[j, i + 1]
                            base_i += tri_left_l[i] + tri_right_l[i + 1] + rect_i
                            v0 = base_i + u_pos[sample, i, 0]
                            v1 = base_i + u_pos[sample, i, 1]
                            for j in range(m):
                                if j == i:
                                    continue
                                lo, hi = (i, j) if i < j else (j, i)
                                v0 += q_bel[j] * p_s[lo, hi, 0] + belief[j] * p_s[lo, hi, 1]
                                v1 += q_bel[j] * p_s[lo, hi, 1] + belief[j] * p_s[lo, hi, 2]
                        value = math.log(max(v1, _TINY)) - math.log(max(v0, _TINY))
                    else:
                        base_i = _lse2(log_c0, _lse2(pref_u[i], suff_u[i + 1]))
                        if not use_sparse:
                            rect_i = -np.inf
                            if i + 1 < m:
                                for j in range(i):
                                    rect_i = _lse2(rect_i, row_suff[j, i + 1])
                            base_i = _lse2(base_i, _lse2(_lse2(tri_left[i], tri_right[i + 1]), rect_i))
                        m0, s0 = (base_i, 1.0) if base_i > -np.inf else (-np.inf, 0.0)
                        m1, s1 = m0, s0
                        lu0_i = log_u0[i]
                        lu1_i = log_u1[i]
                        if lu0_i > -np.inf:
                            m0, s0 = _lse_acc(m0, s0, lu0_i)
                        if lu1_i > -np.inf:
                            m1, s1 = _lse_acc(m1, s1, lu1_i)
                        if use_sparse:
                            for e in range(n_sp):
                                ja = np.int64(nz_pa[sample, e])
                                kb = np.int64(nz_pb[sample, e])
                                if ja != i and kb != i:
                                    tep = log_ep_sp[e]
                                    if tep > -np.inf:
                                        m0, s0 = _lse_acc(m0, s0, tep)
                                        m1, s1 = _lse_acc(m1, s1, tep)
                                else:
                                    other = kb if ja == i else ja
                                    m0, s0, m1, s1 = _accum_log_pair_msg(
                                        log_p_pair[ja, kb, 0], log_p_pair[ja, kb, 1],
                                        log_p_pair[ja, kb, 2], log_p[other], log_q[other], m0, s0, m1, s1,
                                    )
                        else:
                            for j in range(m):
                                if j == i:
                                    continue
                                lo, hi = (i, j) if i < j else (j, i)
                                m0, s0, m1, s1 = _accum_log_pair_msg(
                                    log_p_pair[lo, hi, 0], log_p_pair[lo, hi, 1],
                                    log_p_pair[lo, hi, 2], log_p[j], log_q[j], m0, s0, m1, s1,
                                )
                        v0 = m0 + math.log(s0) if s0 > 0.0 else _LOG_TINY
                        v1 = m1 + math.log(s1) if s1 > 0.0 else _LOG_TINY
                        log_abs = v0 if v0 > _LOG_TINY else _LOG_TINY
                        log_pres = v1 if v1 > _LOG_TINY else _LOG_TINY
                        value = log_pres - log_abs
                else:
                    value = math.log(max(present, _TINY)) - math.log(max(absent, _TINY))
                value = damping * message[sample, i] + (1.0 - damping) * value
                change = abs(value - message[sample, i])
                if change > largest:
                    largest = change
                message[sample, i] = value
                updated[i] += value
        total = updated
        if largest < tolerance:
            converged = True
            break
    return total, converged, iterations


def _loopy_bp_core(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, settings):
    """Unified damped loopy BP with dense ``p_pos`` (backwards-compatible wrapper)."""
    return _loopy_bp_impl(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(guarded),
        prior, settings, np.empty((0, 0, 0)), np.empty((0, 0)),
    )


def _loopy_bp(constants, unaries, couplings, use, prior, settings):
    """Belief log-odds from damped flooding loopy BP (unguarded fast path)."""
    return _loopy_bp_impl(
        constants, unaries, couplings, np.empty(0), np.empty((0, 0, 0)), np.empty((0, 0, 0, 0)), np.empty(0),
        use, np.empty(0, np.bool_), np.bool_(False), prior, settings, np.empty((0, 0, 0)), np.empty((0, 0)),
    )


def _loopy_bp_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, settings):
    """Damped loopy BP with exact O(N m^2) log-space cancellation guard."""
    return _loopy_bp_impl(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, np.ones(len(use), np.bool_),
        np.bool_(True), prior, settings, np.empty((0, 0, 0)), np.empty((0, 0)),
    )


@kernel(overloads=f"f64[1], f64[2], f64[3], {_CORE}, i64[1], f64[1], f64[2], {_FAC}", cache=True, nogil=True)
def _local_fields_impl(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, b, base, field, weights, e_norm):
    """Unified exact local fields and optionally cancellation-guarded base[n] = Q_n(b)."""
    n, m = unaries.shape
    use_fac = p_pos.shape[0] == 0 and e_norm.shape[0] > 0
    p_tmp = np.zeros((m, m, 3)) if (guarded and use_fac) else np.empty((0, 0, 0))
    for sample in range(n):
        if not use[sample]:
            continue
        value = constants[sample]
        for i in range(m):
            acc = unaries[sample, i]
            for j in range(m):
                if j != i and b[j]:
                    acc += couplings[sample, i, j]
            field[sample, i] = acc
            if b[i]:
                value += unaries[sample, i]
                for j in range(i + 1, m):
                    if b[j]:
                        value += couplings[sample, i, j]
        if guarded and sample_guarded[sample] and value < POLYNOMIAL_CANCELLATION * scales[sample]:
            if use_fac:
                _fill_pos_pair_sample(weights[sample], e_norm[sample], m, p_tmp)
                p_s = p_tmp
            else:
                p_s = p_pos[sample]
            value = _eval_positive(c0[sample], u_pos[sample], p_s, b)
        base[sample] = value


def _local_fields_core(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, b, base, field):
    """Unified exact local fields with dense ``p_pos`` (backwards-compatible wrapper)."""
    b_i64 = b if b.dtype == np.int64 else np.ascontiguousarray(b, dtype=np.int64)
    _local_fields_impl(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(guarded),
        b_i64, base, field, np.empty((0, 0, 0)), np.empty((0, 0)),
    )


def _local_fields_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, b, base, field):
    _local_fields_core(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, np.ones(len(use), np.bool_),
        np.bool_(True), b, base, field,
    )


@kernel(
    overloads=f"f64[3], {_CORE}, f64[1], i64[1], f64[1], f64[2], f64[1], f64[2], f64[2], {_FAC}",
    cache=True, nogil=True,
)
def _flip_gains_impl(couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, base, field, single, pair, saddle, weights, e_norm):
    """Single- and pair-flip log-posterior gains plus saddle matrix in O(N m^2) (unguarded and guarded)."""
    n, m = field.shape
    for i in range(m):
        sign = 1.0 - 2.0 * b[i]
        single[i] = sign * prior[i]
        for j in range(i + 1, m):
            pair[i, j] = sign * prior[i] + (1.0 - 2.0 * b[j]) * prior[j]
            saddle[i, j] = 0.0
    log_single = np.empty(m)
    use_fac = p_pos.shape[0] == 0 and e_norm.shape[0] > 0
    p_tmp = np.zeros((m, m, 3)) if (guarded and use_fac) else np.empty((0, 0, 0))
    nz_u = np.empty(_SPARSE_POS_LIMIT, np.int64) if guarded else np.empty(0, np.int64)
    nz_a = np.empty(_SPARSE_POS_LIMIT, np.int64) if guarded else np.empty(0, np.int64)
    nz_b = np.empty(_SPARSE_POS_LIMIT, np.int64) if guarded else np.empty(0, np.int64)
    # Allocate outside the loops so Numba never emits per-iteration NRT refcount traffic on rebound arrays.
    q_single = np.empty(m) if guarded else np.empty(0)
    q_pair = np.empty((m, m)) if guarded else np.empty((0, 0))
    m_mat = np.empty((m, m)) if guarded else np.empty((0, 0))
    tmp = np.empty((m, m)) if guarded else np.empty((0, 0))
    w1 = np.empty((4, m)) if guarded else np.empty((0, 0))
    for sample in range(n):
        if not use[sample]:
            continue
        reference = base[sample]
        log_ref = math.log(max(reference, _TINY))
        use_g = guarded and sample_guarded[sample]
        guard = POLYNOMIAL_CANCELLATION * scales[sample] if use_g else -1.0
        # 0 = unchecked, 1 = sparse (<= _SPARSE_POS_LIMIT nonzeros), 2 = dense probe, 3 = 6-region table built.
        pos_mode = 0
        dense_hits = 0
        nu = 0
        np_cnt = 0
        for i in range(m):
            sign = 1.0 - 2.0 * b[i]
            raw_flipped = reference + sign * field[sample, i]
            if use_g and raw_flipped < guard:
                if pos_mode == 3:
                    flipped = q_single[i]
                else:
                    if pos_mode == 0:
                        if use_fac:
                            _fill_pos_pair_sample(weights[sample], e_norm[sample], m, p_tmp)
                        p_s = p_tmp if use_fac else p_pos[sample]
                        nu, np_cnt = _collect_pos_sparse(u_pos[sample], p_s, nz_u, nz_a, nz_b)
                        pos_mode = 1 if nu >= 0 else 2
                    else:
                        p_s = p_tmp if use_fac else p_pos[sample]
                    if pos_mode == 1:
                        b[i] = 1 - b[i]
                        flipped = _eval_positive_sparse(c0[sample], u_pos[sample], p_s, nz_u, nu, nz_a, nz_b, np_cnt, b)
                        b[i] = 1 - b[i]
                    elif dense_hits + 1 < _DENSE_TABLE_HITS:
                        dense_hits += 1
                        b[i] = 1 - b[i]
                        flipped = _eval_positive(c0[sample], u_pos[sample], p_s, b)
                        b[i] = 1 - b[i]
                    else:
                        _build_pos_flip_tables(c0[sample], u_pos[sample], p_s, b, q_single, q_pair, m_mat, tmp, w1)
                        pos_mode = 3
                        flipped = q_single[i]
            else:
                flipped = raw_flipped
            ls_i = math.log(max(flipped, _TINY))
            log_single[i] = ls_i
            single[i] += ls_i - log_ref
        for i in range(m):
            sign = 1.0 - 2.0 * b[i]
            raw_flipped = reference + sign * field[sample, i]
            ls_i = log_single[i]
            for j in range(i + 1, m):
                other = 1.0 - 2.0 * b[j]
                value = raw_flipped + other * field[sample, j] + sign * other * couplings[sample, i, j]
                if use_g and value < guard:
                    if pos_mode == 3:
                        value = q_pair[i, j]
                    else:
                        if pos_mode == 0:
                            if use_fac:
                                _fill_pos_pair_sample(weights[sample], e_norm[sample], m, p_tmp)
                            p_s = p_tmp if use_fac else p_pos[sample]
                            nu, np_cnt = _collect_pos_sparse(u_pos[sample], p_s, nz_u, nz_a, nz_b)
                            pos_mode = 1 if nu >= 0 else 2
                        else:
                            p_s = p_tmp if use_fac else p_pos[sample]
                        if pos_mode == 1:
                            b[i] = 1 - b[i]
                            b[j] = 1 - b[j]
                            value = _eval_positive_sparse(c0[sample], u_pos[sample], p_s, nz_u, nu, nz_a, nz_b, np_cnt, b)
                            b[j] = 1 - b[j]
                            b[i] = 1 - b[i]
                        elif dense_hits + 1 < _DENSE_TABLE_HITS:
                            dense_hits += 1
                            b[i] = 1 - b[i]
                            b[j] = 1 - b[j]
                            value = _eval_positive(c0[sample], u_pos[sample], p_s, b)
                            b[j] = 1 - b[j]
                            b[i] = 1 - b[i]
                        else:
                            _build_pos_flip_tables(c0[sample], u_pos[sample], p_s, b, q_single, q_pair, m_mat, tmp, w1)
                            pos_mode = 3
                            value = q_pair[i, j]
                l11 = math.log(max(value, _TINY))
                pair[i, j] += l11 - log_ref
                saddle[i, j] += _saddle_weight(log_ref, ls_i, log_single[j], l11)


@kernel(
    overloads=f"f64[3], {_CORE}, f64[1], i8[1]|i64[1], f64[1], f64[2], f64[1], f64[2], f64[2]",
    cache=True, nogil=True,
)
def _flip_gains_core(couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, base, field, single, pair, saddle):
    """Single- and pair-flip gains with dense ``p_pos`` (backwards-compatible wrapper)."""
    _flip_gains_impl(
        couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b.astype(np.int64), base, field,
        single, pair, saddle, np.empty((0, 0, 0)), np.empty((0, 0)),
    )


@kernel(
    overloads=f"f64[1], f64[2], f64[3], {_CORE}, f64[1], i64[1], f64[1], f64[2], f64[1], f64[2], f64[2], f64[1], {_FAC}",
    cache=True, nogil=True,
)
def _ascend_core(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, base, field, single, pair, saddle, settings, weights, e_norm):
    """Unified steepest single/pair-flip ascent of b in place; base, field, single, pair, saddle end at b."""
    m = len(b)
    limit = int(settings[SETTING_ASCENT_BACKSTOP])
    improvement = settings[SETTING_IMPROVEMENT]
    reverse = settings[SETTING_REVERSE] > 0.5
    steps = 0
    backstop = False
    while True:
        _local_fields_impl(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, b, base, field, weights, e_norm)
        _flip_gains_impl(couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, base, field, single, pair, saddle, weights, e_norm)
        largest = -np.inf
        for i in range(m):
            if single[i] > largest:
                largest = single[i]
        for i in range(m):
            for j in range(i + 1, m):
                if pair[i, j] > largest:
                    largest = pair[i, j]
        first = -1
        second = -1
        if largest > improvement:
            cut = largest - improvement
            for t in range(m):
                i = m - 1 - t if reverse else t
                if single[i] >= cut:
                    first = i
                    break
            if first < 0:
                for t in range(m):
                    i = m - 1 - t if reverse else t
                    for u in range(m):
                        j = m - 1 - u if reverse else u
                        if j > i and pair[i, j] >= cut:
                            first = i
                            second = j
                            break
                    if first >= 0:
                        break
        if first < 0:
            break
        if steps >= limit:
            backstop = True
            break
        b[first] = 1 - b[first]
        if second >= 0:
            b[second] = 1 - b[second]
        steps += 1
    return steps, backstop


@kernel(overloads="f64[1], f64[2], f64[1]", cache=True, nogil=True)
def _locally_uncertain(single, pair, settings):
    """Founders whose single flip or some pair flip costs at most SITE_CERTAIN_NATS."""
    m = len(single)
    cost = settings[SETTING_CERTAIN_NATS]
    uncertain = np.empty(m, np.bool_)
    for i in range(m):
        uncertain[i] = not single[i] < -cost
    for i in range(m):
        for j in range(i + 1, m):
            if not pair[i, j] < -cost:
                uncertain[i] = True
                uncertain[j] = True
    return uncertain


@kernel(overloads="f64[1], b[1], f64[1], i64[1]", cache=True, nogil=True)
def _log_posterior(base, use, prior, b):
    """sum_n log Q_n(b) + prior . b, from base[n] = Q_n(b)."""
    value = 0.0
    for sample in range(len(base)):
        if use[sample]:
            value += math.log(max(base[sample], _TINY))
    for i in range(len(b)):
        if b[i]:
            value += prior[i]
    return value


@kernel(overloads=f"f64[1], f64[2], f64[3], {_CORE}, f64[1], i64[1], f64[1], {_FAC}", cache=True, nogil=True)
def _ascended_core(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, start, settings, weights, e_norm):
    n, m = unaries.shape
    b = start.copy()
    base = np.zeros(n)
    field = np.zeros((n, m))
    single = np.empty(m)
    pair = np.zeros((m, m))
    saddle = np.zeros((m, m))
    steps, backstop = _ascend_core(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded,
        prior, b, base, field, single, pair, saddle, settings, weights, e_norm,
    )
    return b, base, field, single, pair, saddle, _log_posterior(base, use, prior, b), steps, backstop


def _ascended(constants, unaries, couplings, use, prior, start, settings):
    start_i64 = start if start.dtype == np.int64 else np.ascontiguousarray(start, dtype=np.int64)
    b, base, field, single, pair, _, value, steps, backstop = _ascended_core(
        constants, unaries, couplings, np.empty(0), np.empty((0, 0, 0)), np.empty((0, 0, 0, 0)), np.empty(0),
        use, np.empty(0, np.bool_), np.bool_(False),
        prior, start_i64, settings, np.empty((0, 0, 0)), np.empty((0, 0)),
    )
    return b, base, field, single, pair, value, steps, backstop


def _ascended_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, start, settings):
    start_i64 = start if start.dtype == np.int64 else np.ascontiguousarray(start, dtype=np.int64)
    b, base, field, single, pair, _, value, steps, backstop = _ascended_core(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, np.ones(len(use), np.bool_),
        np.bool_(True), prior, start_i64, settings, np.empty((0, 0, 0)), np.empty((0, 0)),
    )
    return b, base, field, single, pair, value, steps, backstop


@kernel(overloads=f"f64[1], f64[2], f64[3], {_CORE}, i64[1], i64[1], {_FAC}", cache=True, nogil=True)
def _core_cube_impl(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, b, core, weights, e_norm):
    """Unified core-cube log likelihood of every core assignment (folded O(m^2 + 2^c) positive fallback when guarded)."""
    n, m = unaries.shape
    c = len(core)
    count = 1 << c
    inside = np.zeros(m, np.bool_)
    for t in range(c):
        inside[core[t]] = True
    log_likelihood = np.zeros(count)
    unary = np.empty(c)
    coupling = np.zeros((c, c))
    half = max(1, count >> 1)
    use_fac = p_pos.shape[0] == 0 and e_norm.shape[0] > 0
    p_tmp = np.zeros((m, m, 3)) if (guarded and use_fac) else np.empty((0, 0, 0))
    u_r = np.empty((c, 2)) if guarded else np.empty((0, 0))
    p_r = np.empty((c, c, 3)) if guarded else np.empty((0, 0, 0))
    pos_vals = np.empty(count) if guarded else np.empty(0)
    d0 = np.empty(half) if guarded else np.empty(0)
    d1 = np.empty(half) if guarded else np.empty(0)
    for sample in range(n):
        if not use[sample]:
            continue
        constant = constants[sample]
        for i in range(m):
            if not inside[i] and b[i]:
                constant += unaries[sample, i]
                for j in range(i + 1, m):
                    if not inside[j] and b[j]:
                        constant += couplings[sample, i, j]
        for t in range(c):
            i = core[t]
            acc = unaries[sample, i]
            for j in range(m):
                if not inside[j] and b[j]:
                    acc += couplings[sample, i, j]
            unary[t] = acc
            for u in range(t + 1, c):
                val_c = couplings[sample, i, core[u]]
                coupling[t, u] = val_c
                coupling[u, t] = val_c
        values = quadratic_values(constant, unary, coupling)
        use_g = guarded and sample_guarded[sample]
        guard = POLYNOMIAL_CANCELLATION * scales[sample] if use_g else -1.0
        has_pos = False
        for code in range(count):
            val = values[code]
            if use_g and val < guard:
                if not has_pos:
                    if use_fac:
                        _fill_pos_pair_sample(weights[sample], e_norm[sample], m, p_tmp)
                        p_s = p_tmp
                    else:
                        p_s = p_pos[sample]
                    c0_r = _fold_positive_core(c0[sample], u_pos[sample], p_s, b, core, inside, u_r, p_r)
                    _positive_quadratic_values(c0_r, u_r, p_r, pos_vals, d0, d1)
                    has_pos = True
                val = pos_vals[code]
            log_likelihood[code] += math.log(max(val, _TINY))
    return log_likelihood


@kernel(overloads=f"f64[1], f64[2], f64[3], {_CORE}, i64[1], i64[1]", cache=True, nogil=True)
def _core_cube_core(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, b, core):
    """Unified core-cube log likelihood with dense ``p_pos`` (backwards-compatible wrapper)."""
    return _core_cube_impl(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded,
        b, core, np.empty((0, 0, 0)), np.empty((0, 0)),
    )


def _core_cube_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, b, core):
    return _core_cube_core(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, np.ones(len(use), np.bool_),
        np.bool_(True), b, core,
    )


@kernel(overloads="i64, i64", cache=True, nogil=True)
def _binomial(n, k):
    if k < 0 or k > n:
        return 0
    value = 1
    for t in range(1, k + 1):
        value = value * (n - k + t) // t
    return value


@kernel(overloads="i64, f64[1]", cache=True, nogil=True)
def ball_radius(core_size: int, settings: np.ndarray) -> int:
    """Largest radius within SITE_BALL_CONFIGURATIONS without overriding the configuration budget at large core_size."""
    budget = int(settings[SETTING_BALL_CONFIGURATIONS])
    radius = 0
    size = 1
    while radius < core_size and size + _binomial(core_size, radius + 1) <= budget:
        radius += 1
        size += _binomial(core_size, radius)
    floor = min(int(settings[SETTING_BALL_MINIMUM_RADIUS]), core_size)
    if radius == 0 and floor > 0:
        return 1
    return radius


@kernel(overloads="i64, i64", cache=True, nogil=True)
def _ball_flips(core_size, radius):
    """Flip sets of the ball: the centre, then lexicographic subsets of size 1..radius."""
    count = 0
    for size in range(radius + 1):
        count += _binomial(core_size, size)
    width = max(radius, 1)
    flips = np.full((count, width), -1, np.int8)
    sizes = np.zeros(count, np.int8)
    combination = np.empty(width, np.int64)
    index = 1
    for size in range(1, radius + 1):
        for t in range(size):
            combination[t] = t
        while True:
            sizes[index] = size
            for t in range(size):
                flips[index, t] = combination[t]
            index += 1
            t = size - 1
            while t >= 0 and combination[t] == core_size - size + t:
                t -= 1
            if t < 0:
                break
            combination[t] += 1
            for u in range(t + 1, size):
                combination[u] = combination[u - 1] + 1
    return flips, sizes


@kernel(
    overloads=f"f64[3], {_CORE}, f64[1], i64[1], i64[1], i8[2], i8[1], f64[1], f64[2], f64[1], f64[1], {_FAC}",
    cache=True, nogil=True,
)
def _ball_weights_impl(couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, core, flips, sizes, base, field, log_likelihood, log_prior, weights, e_norm):
    """Relative log likelihood and log prior of every ball configuration (O(m^2) zero-subtraction guarded fallback)."""
    n, m = field.shape
    count = len(sizes)
    c = len(core)
    core_sign = np.empty(c, np.float64)
    signed_prior = np.empty(c, np.float64)
    for t in range(c):
        i = core[t]
        sign = 1.0 - 2.0 * b[i]
        core_sign[t] = sign
        signed_prior[t] = sign * prior[i]
    for config in range(count):
        log_likelihood[config] = 0.0
        pval = 0.0
        for a in range(sizes[config]):
            pval += signed_prior[flips[config, a]]
        log_prior[config] = pval
    s_field = np.empty(c, np.float64)
    s_coup = np.empty((c, c), np.float64)
    pair_val = np.empty((c, c), np.float64)
    use_fac = p_pos.shape[0] == 0 and e_norm.shape[0] > 0
    p_tmp = np.zeros((m, m, 3)) if (guarded and use_fac) else np.empty((0, 0, 0))
    nz_u = np.empty(_SPARSE_POS_LIMIT, np.int64) if guarded else np.empty(0, np.int64)
    nz_a = np.empty(_SPARSE_POS_LIMIT, np.int64) if guarded else np.empty(0, np.int64)
    nz_b = np.empty(_SPARSE_POS_LIMIT, np.int64) if guarded else np.empty(0, np.int64)
    q_single = np.empty(m) if guarded else np.empty(0)
    q_pair = np.empty((m, m)) if guarded else np.empty((0, 0))
    m_mat = np.empty((m, m)) if guarded else np.empty((0, 0))
    tmp = np.empty((m, m)) if guarded else np.empty((0, 0))
    w1 = np.empty((4, m)) if guarded else np.empty((0, 0))
    need_fold = False
    if guarded:
        for config in range(1, count):
            if sizes[config] >= 3:
                need_fold = True
                break
    inside = np.zeros(m, np.bool_) if need_fold else np.empty(0, np.bool_)
    b_core = np.empty(c, np.int64) if need_fold else np.empty(0, np.int64)
    u_r = np.empty((c, 2)) if need_fold else np.empty((0, 0))
    p_r = np.empty((c, c, 3)) if need_fold else np.empty((0, 0, 0))
    if need_fold:
        for t in range(c):
            ct = core[t]
            inside[ct] = True
            b_core[t] = b[ct]
    for sample in range(n):
        if not use[sample]:
            continue
        reference = base[sample]
        log_reference = math.log(max(reference, _TINY))
        use_g = guarded and sample_guarded[sample]
        guard = POLYNOMIAL_CANCELLATION * scales[sample] if use_g else -1.0
        pos_mode = 0
        dense_hits = 0
        has_fold = False
        c0_r = 0.0
        q_base = 0.0
        nu = 0
        np_cnt = 0
        for t in range(c):
            ci = core[t]
            st = core_sign[t]
            ft = st * field[sample, ci]
            s_field[t] = ft
            s_coup[t, t] = 0.0
            for u in range(t):
                cu = core[u]
                su = core_sign[u]
                sc_tu = st * su * couplings[sample, ci, cu]
                sc_ut = st * su * couplings[sample, cu, ci]
                s_coup[t, u] = sc_tu
                s_coup[u, t] = sc_ut
                pair_val[u, t] = (reference + s_field[u]) + ft + sc_tu
                pair_val[t, u] = (reference + ft) + s_field[u] + sc_ut
        for config in range(1, count):
            sz = sizes[config]
            if sz == 0:
                value = reference
            elif sz == 1:
                value = reference + s_field[flips[config, 0]]
            elif sz == 2:
                value = pair_val[flips[config, 0], flips[config, 1]]
            elif sz == 3:
                t0, t1, t2 = flips[config, 0], flips[config, 1], flips[config, 2]
                value = pair_val[t0, t1] + s_field[t2] + s_coup[t2, t0] + s_coup[t2, t1]
            else:
                value = pair_val[flips[config, 0], flips[config, 1]]
                for a in range(2, sz):
                    ta = flips[config, a]
                    value += s_field[ta]
                    for d in range(a):
                        value += s_coup[ta, flips[config, d]]
            if use_g and value < guard:
                if pos_mode == 0:
                    if use_fac:
                        _fill_pos_pair_sample(weights[sample], e_norm[sample], m, p_tmp)
                    p_s = p_tmp if use_fac else p_pos[sample]
                    nu, np_cnt = _collect_pos_sparse(u_pos[sample], p_s, nz_u, nz_a, nz_b)
                    pos_mode = 1 if nu >= 0 else 2
                else:
                    p_s = p_tmp if use_fac else p_pos[sample]
                if pos_mode == 2 and sz <= 2 and dense_hits + 1 >= _DENSE_TABLE_HITS:
                    q_base = _build_pos_flip_tables(c0[sample], u_pos[sample], p_s, b, q_single, q_pair, m_mat, tmp, w1)
                    pos_mode = 3
                if sz <= 2 and pos_mode == 3:
                    if sz == 0:
                        value = q_base
                    elif sz == 1:
                        value = q_single[core[flips[config, 0]]]
                    else:
                        ci = core[flips[config, 0]]
                        cj = core[flips[config, 1]]
                        value = q_pair[ci, cj] if ci < cj else (q_pair[cj, ci] if cj < ci else q_base)
                elif pos_mode == 1 or sz <= 2:
                    for a in range(sz):
                        idx_f = core[flips[config, a]]
                        b[idx_f] = 1 - b[idx_f]
                    if pos_mode == 1:
                        value = _eval_positive_sparse(c0[sample], u_pos[sample], p_s, nz_u, nu, nz_a, nz_b, np_cnt, b)
                    else:
                        dense_hits += 1
                        value = _eval_positive(c0[sample], u_pos[sample], p_s, b)
                    for a in range(sz):
                        idx_f = core[flips[config, a]]
                        b[idx_f] = 1 - b[idx_f]
                else:
                    if not has_fold:
                        c0_r = _fold_positive_core(c0[sample], u_pos[sample], p_s, b, core, inside, u_r, p_r)
                        has_fold = True
                    for a in range(sz):
                        t_f = flips[config, a]
                        b_core[t_f] = 1 - b_core[t_f]
                    value = _eval_positive(c0_r, u_r, p_r, b_core)
                    for a in range(sz):
                        t_f = flips[config, a]
                        b_core[t_f] = 1 - b_core[t_f]
            log_likelihood[config] += math.log(max(value, _TINY)) - log_reference


@kernel(
    overloads=(
        f"f64[3], {_CORE}, f64[1], i8[1]|i64[1], i64[1], i8[2], i8[1], f64[1], f64[2], f64[1], f64[1]",
        f"f64[3], {_CORE}, f64[1], i64[1], i64[1], i64[2], i64[1], f64[1], f64[2], f64[1], f64[1]",
    ),
    cache=True, nogil=True,
)
def _ball_weights_core(couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, core, flips, sizes, base, field, log_likelihood, log_prior):
    """Relative ball log likelihoods with dense ``p_pos`` (backwards-compatible wrapper)."""
    _ball_weights_impl(
        couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior,
        b.astype(np.int64), core, flips.astype(np.int8), sizes.astype(np.int8),
        base, field, log_likelihood, log_prior, np.empty((0, 0, 0)), np.empty((0, 0)),
    )


def _ball_weights(couplings, use, prior, b, core, flips, sizes, base, field, log_likelihood, log_prior):
    b_i64 = b if b.dtype == np.int64 else np.ascontiguousarray(b, dtype=np.int64)
    flips_i8 = flips if flips.dtype == np.int8 else np.ascontiguousarray(flips, dtype=np.int8)
    sizes_i8 = sizes if sizes.dtype == np.int8 else np.ascontiguousarray(sizes, dtype=np.int8)
    _ball_weights_impl(
        couplings, np.empty(0), np.empty((0, 0, 0)), np.empty((0, 0, 0, 0)), np.empty(0),
        use, np.empty(0, np.bool_), np.bool_(False),
        prior, b_i64, core, flips_i8, sizes_i8, base, field, log_likelihood, log_prior,
        np.empty((0, 0, 0)), np.empty((0, 0)),
    )


_ball_weights.kernel_declaration = _ball_weights_impl.kernel_declaration  # type: ignore[attr-defined]
_ball_weights.overloads = _ball_weights_impl.overloads  # type: ignore[attr-defined]
_ball_weights.signatures = _ball_weights_impl.overloads.keys()  # type: ignore[attr-defined]


@kernel(overloads="i64[1], i64[1], i8[2], i8[1], f64[1]", cache=True, nogil=True)
def _ball_log_prior(b, core, flips, sizes, prior):
    """Core log prior from the centre and each sparse set of flips, O(B * radius)."""
    centre = 0.0
    for t in range(len(core)):
        if b[core[t]]:
            centre += prior[core[t]]
    out = np.empty(len(sizes))
    for config in range(len(sizes)):
        value = centre
        for a in range(sizes[config]):
            i = core[flips[config, a]]
            value += (1.0 - 2.0 * b[i]) * prior[i]
        out[config] = value
    return out


@kernel(overloads="i8[2], i64[1], f64[1]", cache=True, nogil=True)
def _core_log_prior(rows, core, prior):
    """prior . b over the core bits of every support row."""
    out = np.zeros(len(rows))
    for row in range(len(rows)):
        for t in range(len(core)):
            if rows[row, t]:
                out[row] += prior[core[t]]
    return out


@kernel(
    overloads=f"f64[1], f64[2], f64[3], {_CORE}, f64[1], i64[1], i64[1], f64[1], f64[2], f64[1], {_FAC}",
    cache=True,
    nogil=True,
)
def _core_ball_core(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, core, base, field, settings, weights, e_norm):
    """Unified recentred sparse Hamming ball; b, base, and field end at its centre."""
    radius = ball_radius(len(core), settings)
    limit = int(settings[SETTING_RECENTRE_BACKSTOP])
    flips, sizes = _ball_flips(len(core), radius)
    count = len(sizes)
    log_likelihood = np.empty(count)
    log_prior = np.empty(count)
    recentres = 0
    backstop = False
    improvement = settings[SETTING_IMPROVEMENT]
    reverse = settings[SETTING_REVERSE] > 0.5
    while True:
        _ball_weights_impl(
            couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded,
            prior, b, core, flips, sizes, base, field, log_likelihood, log_prior, weights, e_norm,
        )
        largest = 0.0
        for config in range(1, count):
            val = log_likelihood[config] + log_prior[config]
            if val > largest:
                largest = val
        best = 0
        if largest > improvement:
            cut = largest - improvement
            for config in range(1, count):
                if log_likelihood[config] + log_prior[config] >= cut:
                    best = config
                    break
            if reverse:
                for config in range(best + 1, count):
                    if sizes[config] != sizes[best]:
                        break
                    if log_likelihood[config] + log_prior[config] >= cut:
                        best = config
        if best == 0:
            break
        if recentres >= limit:
            backstop = True
            break
        for a in range(sizes[best]):
            i = core[flips[best, a]]
            b[i] = 1 - b[i]
        recentres += 1
        _local_fields_impl(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, b, base, field, weights, e_norm)
    centre = 0.0
    for sample in range(len(base)):
        if use[sample]:
            centre += math.log(max(base[sample], _TINY))
    for config in range(count):
        log_likelihood[config] += centre
    log_prior = _ball_log_prior(b, core, flips, sizes, prior)
    return radius, flips, sizes, log_likelihood, log_prior, recentres, backstop


def _core_ball_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, b, core, base, field, settings):
    return _core_ball_core(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, np.ones(len(use), np.bool_),
        np.bool_(True), prior, b, core, base, field, settings, np.empty((0, 0, 0)), np.empty((0, 0)),
    )


_core_ball_guarded.kernel_declaration = _core_ball_core.kernel_declaration  # type: ignore[attr-defined]
_core_ball_guarded.overloads = _core_ball_core.overloads  # type: ignore[attr-defined]
_core_ball_guarded.signatures = _core_ball_core.overloads.keys()  # type: ignore[attr-defined]


@kernel(overloads="f64[2], f64[3], b[1], f64[1]", cache=True, nogil=True)
def _active_bits(unaries, couplings, use, prior):
    """Exact 0/1-swap-invariant mask of bits entering the prior or at least one used sample's quadratic."""
    n, m = unaries.shape
    active = np.zeros(m, np.bool_)
    for i in range(m):
        if prior[i] != 0.0:
            active[i] = True
    for sample in range(n):
        if not use[sample]:
            continue
        for i in range(m):
            if active[i]:
                continue
            if unaries[sample, i] != 0.0:
                active[i] = True
                continue
            for j in range(m):
                if couplings[sample, i, j] != 0.0:
                    active[i] = True
                    break
    n_active = 0
    for i in range(m):
        if active[i]:
            n_active += 1
    return active, n_active


@kernel(overloads="f64[2], b[1], f64", cache=True, nogil=True)
def _interaction_components(saddle, active_bit, threshold):
    """Connected components of the 0/1-swap-invariant non-monotone saddle graph on active founders (A15-04)."""
    m = len(active_bit)
    adj = np.zeros((m, m), np.bool_)
    for i in range(m):
        if not active_bit[i]:
            continue
        for j in range(i + 1, m):
            if active_bit[j] and saddle[i, j] > threshold:
                adj[i, j] = True
                adj[j, i] = True
    comp_id = np.full(m, -1, np.int64)
    comp_sizes = np.zeros(m, np.int64)
    queue = np.empty(m, np.int64)
    n_comps = 0
    for root in range(m):
        if not active_bit[root] or comp_id[root] >= 0:
            continue
        comp_id[root] = n_comps
        head = 0
        tail = 1
        queue[0] = root
        while head < tail:
            u = queue[head]
            head += 1
            for v in range(m):
                if active_bit[v] and comp_id[v] < 0 and adj[u, v]:
                    comp_id[v] = n_comps
                    queue[tail] = v
                    tail += 1
        comp_sizes[n_comps] = tail
        n_comps += 1
    return comp_id, comp_sizes, n_comps


@kernel(overloads="f64[2], b[1]", cache=True, nogil=True)
def _component_masks(saddle, active_bit):
    """Deduplicated size >= 2 component masks at both weak (0.05) and strong (1.5) saddle thresholds (A15-04, A37-08)."""
    m = len(active_bit)
    max_masks = 2 * (m // 2)
    if max_masks < 1:
        return np.zeros((0, m), np.bool_), np.zeros(0, np.int64), 0
    masks = np.zeros((max_masks, m), np.bool_)
    mask_sizes = np.zeros(max_masks, np.int64)
    n_masks = 0
    for pass_idx in range(2):
        threshold = _COMPONENT_INTERACTION_NATS if pass_idx == 0 else _STRONG_COMPONENT_INTERACTION_NATS
        comp_id, comp_sizes, n_comps = _interaction_components(saddle, active_bit, threshold)
        for cid in range(n_comps):
            sz = comp_sizes[cid]
            if sz < 2:
                continue
            dup = False
            for prev in range(n_masks):
                if mask_sizes[prev] != sz:
                    continue
                same = True
                for i in range(m):
                    if masks[prev, i] != (comp_id[i] == cid):
                        same = False
                        break
                if same:
                    dup = True
                    break
            if not dup:
                for i in range(m):
                    masks[n_masks, i] = comp_id[i] == cid
                mask_sizes[n_masks] = sz
                n_masks += 1
    return masks, mask_sizes, n_masks


@kernel(overloads="i64[2], f64[2], f64[1], i64, i64[1], f64[1], f64", cache=True, nogil=True)
def _store_candidate(cand_b, cand_single, cand_vals, n_cands, b_in, single_in, val_in):
    """Insert a competing optimum into a fixed-cap buffer, replacing the lowest-value entry if full."""
    cap, m = cand_b.shape
    if n_cands < cap:
        slot = n_cands
        n_cands += 1
    else:
        slot = 0
        worst = cand_vals[0]
        for idx in range(1, cap):
            if cand_vals[idx] < worst:
                worst = cand_vals[idx]
                slot = idx
        if val_in <= worst:
            return n_cands
    for i in range(m):
        cand_b[slot, i] = b_in[i]
        cand_single[slot, i] = single_in[i]
    cand_vals[slot] = val_in
    return n_cands


@kernel(overloads="f64[1], f64[2], b[1], f64[1], b", cache=True, nogil=True)
def _build_active_core(single, pair, active_bit, settings, factorize_inactive):
    """Ordered indices of uncertain founders (excluding zero-evidence bits when ``factorize_inactive`` is True)."""
    m = len(single)
    uncertain = _locally_uncertain(single, pair, settings)
    c = 0
    for i in range(m):
        if uncertain[i] and (active_bit[i] or not factorize_inactive):
            c += 1
    core = np.empty(c, np.int64)
    pos = 0
    for i in range(m):
        if uncertain[i] and (active_bit[i] or not factorize_inactive):
            core[pos] = i
            pos += 1
    return core


@kernel(
    overloads="i64[1], f64[1], f64, i64[1], b[1], f64[1], i64[2], f64[2], f64[1], i64*3, f64[1]",
    cache=True, nogil=True,
)
def _detect_multimodal(b, single, value, core, active_bit, carrier_mass, cand_b, cand_single, cand_vals, n_cands, method, radius, settings):
    """Flag barrier-trapped carried multimodal basins that are not covered by the enumerated support."""
    m = len(b)
    in_core = np.zeros(m, np.bool_)
    for t in range(len(core)):
        in_core[core[t]] = True
    multimodal_bits = np.zeros(m, np.bool_)
    req_mask = np.zeros(m, np.bool_)
    improvement = settings[SETTING_IMPROVEMENT]
    mm_nats = settings[SETTING_MULTIMODAL_NATS]
    flagged = False
    for idx in range(n_cands):
        if cand_vals[idx] < value - mm_nats:
            continue
        n_carried_bar = 0
        d_req = 0
        req_outside_core = False
        for i in range(m):
            if cand_b[idx, i] != b[i] and active_bit[i]:
                bar_b = single[i] < -improvement
                bar_c = cand_single[idx, i] < -improvement
                if bar_b and bar_c and carrier_mass[i] >= _MIN_MULTIMODAL_MASS:
                    n_carried_bar += 1
                if bar_b or bar_c:
                    req_mask[i] = True
                    d_req += 1
                    if not in_core[i]:
                        req_outside_core = True
                else:
                    req_mask[i] = False
            else:
                req_mask[i] = False
        if n_carried_bar > 0 and (req_outside_core or (method == METHOD_CORE_BALL and d_req > radius)):
            flagged = True
            for i in range(m):
                if req_mask[i]:
                    multimodal_bits[i] = True
    return flagged, multimodal_bits


@kernel(overloads=f"f64[1], f64[2], f64[3], {_CORE}, f64[1], f64[1], f64[1], b, {_FAC}", cache=True, nogil=True)
def _compact_core_support_full(
    constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, carrier_mass, settings, factorize_inactive, weights, e_norm
):
    """Unified Steps A-D uncertain-core support (returning candidates and gains for symmetric multi-ball union)."""
    _, m = unaries.shape
    info: np.ndarray = np.zeros(INFO_FIELDS, np.int64)
    improvement = settings[SETTING_IMPROVEMENT]
    active_bit, n_active = _active_bits(unaries, couplings, use, prior)
    total, converged, _ = _loopy_bp_impl(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, settings, weights, e_norm
    )
    if not converged:
        info[INFO_BP_NONCONVERGED] = 1
    start = np.zeros(m, np.int64)
    reverse = settings[SETTING_REVERSE] > 0.5
    for i in range(m):
        if total[i] > 0.0 or (reverse and total[i] == 0.0):
            start[i] = 1
    b, base, field, single, pair, saddle, value, steps, backstop = _ascended_core(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, start, settings, weights, e_norm
    )
    other, base_o, field_o, single_o, pair_o, saddle_o, value_o, steps_o, backstop_o = _ascended_core(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, 1 - start, settings, weights, e_norm
    )
    info[INFO_ASCENT_STEPS] = steps + steps_o
    if backstop or backstop_o:
        info[INFO_ASCENT_BACKSTOP] = 1
    if value_o > value + improvement:
        b, other = other, b
        base, field = base_o, field_o
        single, single_o = single_o, single
        pair, saddle = pair_o, saddle_o
        value, value_o = value_o, value
        info[INFO_COMPLEMENT_MODE] = 1

    # Step B: per-component complement search on non-monotone saddle graph (size >= 2 at 0.05 & 1.5 nats).
    cap = 4 * (m // 2) + _MAX_CORE_REFRESHES + 4
    cand_b = np.empty((cap, m), np.int64)
    cand_single = np.empty((cap, m), np.float64)
    cand_vals = np.empty(cap, np.float64)
    for i in range(m):
        cand_b[0, i] = other[i]
        cand_single[0, i] = single_o[i]
    cand_vals[0] = value_o
    n_cands = np.int64(1)
    rebuilt = False
    while True:
        masks, mask_sizes, n_masks = _component_masks(saddle, active_bit)
        any_upgraded = False
        for mid in range(n_masks):
            sz = mask_sizes[mid]
            cand_start = b.copy()
            for i in range(m):
                if masks[mid, i]:
                    cand_start[i] = 1 - b[i]
            if sz == n_active:
                matches_other = True
                for i in range(m):
                    if active_bit[i] and cand_start[i] != cand_b[0, i]:
                        matches_other = False
                        break
                if matches_other:
                    continue
            cand, base_c, field_c, single_c, pair_c, saddle_c, val_c, steps_c, backstop_c = _ascended_core(
                constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, cand_start, settings, weights, e_norm
            )
            info[INFO_ASCENT_STEPS] += steps_c
            if backstop_c:
                info[INFO_ASCENT_BACKSTOP] = 1
            if val_c > value + improvement:
                n_cands = _store_candidate(cand_b, cand_single, cand_vals, n_cands, b, single, value)
                b, base, field, single, pair, saddle, value = cand, base_c, field_c, single_c, pair_c, saddle_c, val_c
                any_upgraded = True
            else:
                n_cands = _store_candidate(cand_b, cand_single, cand_vals, n_cands, cand, single_c, val_c)
        if any_upgraded and not rebuilt:
            rebuilt = True
        else:
            break

    # Step C: core enumeration with ball-recentre core refresh.
    core = _build_active_core(single, pair, active_bit, settings, factorize_inactive)
    exact_bits = int(settings[SETTING_EXACT_BITS])
    recentre_limit = int(settings[SETTING_RECENTRE_BACKSTOP])
    total_recentres = 0
    refreshes = 0
    rows = np.empty((0, 0), np.int8)
    flips = np.empty((0, 0), np.int8)
    sizes = np.empty(0, np.int8)
    log_likelihood = np.empty(0, np.float64)
    log_prior = np.empty(0, np.float64)
    while True:
        c = len(core)
        info[INFO_CORE] = c
        rows = np.empty((0, 0), np.int8)
        flips = np.empty((0, 0), np.int8)
        sizes = np.empty(0, np.int8)
        if c <= exact_bits:
            info[INFO_METHOD] = METHOD_CORE_CUBE
            info[INFO_RADIUS] = 0
            log_likelihood = _core_cube_impl(
                constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, b, core, weights, e_norm
            )
            count = len(log_likelihood)
            rows = np.empty((count, c), np.int8)
            for code in range(count):
                for t in range(c):
                    rows[code, t] = (code >> t) & 1
            log_prior = _core_log_prior(rows, core, prior)
            break
        info[INFO_METHOD] = METHOD_CORE_BALL
        if total_recentres > 0:
            ball_settings = settings.copy()
            rem = recentre_limit - total_recentres
            ball_settings[SETTING_RECENTRE_BACKSTOP] = float(rem if rem > 0 else 0)
        else:
            ball_settings = settings
        b_before = b.copy()
        single_before = single.copy()
        value_before = value
        radius, flips, sizes, log_likelihood, log_prior, recentres, hit = _core_ball_core(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, core, base, field, ball_settings, weights, e_norm
        )
        info[INFO_RADIUS] = radius
        total_recentres += recentres
        info[INFO_RECENTRES] = total_recentres
        if recentres > 0:
            n_cands = _store_candidate(cand_b, cand_single, cand_vals, n_cands, b_before, single_before, value_before)
        if hit:
            info[INFO_RECENTRE_BACKSTOP] = 1
            if recentres > 0:
                _flip_gains_impl(couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, base, field, single, pair, saddle, weights, e_norm)
                value = _log_posterior(base, use, prior, b)
            break
        if recentres == 0:
            break
        if refreshes >= _MAX_CORE_REFRESHES:
            _flip_gains_impl(couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, base, field, single, pair, saddle, weights, e_norm)
            value = _log_posterior(base, use, prior, b)
            break
        steps_r, backstop_r = _ascend_core(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, base, field, single, pair, saddle, settings, weights, e_norm
        )
        info[INFO_ASCENT_STEPS] += steps_r
        if backstop_r:
            info[INFO_ASCENT_BACKSTOP] = 1
        value = _log_posterior(base, use, prior, b)
        new_core = _build_active_core(single, pair, active_bit, settings, factorize_inactive)
        core_changed = len(new_core) != c
        if not core_changed:
            for t in range(c):
                if new_core[t] != core[t]:
                    core_changed = True
                    break
        if not core_changed and steps_r == 0:
            break
        core = new_core
        refreshes += 1

    flagged, multimodal_bits = _detect_multimodal(
        b, single, value, core, active_bit, carrier_mass, cand_b, cand_single, cand_vals, n_cands, info[INFO_METHOD], info[INFO_RADIUS], settings
    )
    if flagged:
        info[INFO_MULTIMODAL] = 1
    return (
        b, core, rows, flips, sizes, log_likelihood, log_prior, base, field, info, active_bit, multimodal_bits,
        single, pair, value, cand_b, cand_vals, n_cands,
    )


def _compact_core_support(constants, unaries, couplings, use, prior, carrier_mass, settings, factorize_inactive=True):
    mass_cw = np.require(carrier_mass, dtype=np.float64, requirements=("C", "W"))
    res = _compact_core_support_full(
        constants, unaries, couplings, np.empty(0), np.empty((0, 0, 0)), np.empty((0, 0, 0, 0)), np.empty(0),
        use, np.empty(0, np.bool_), np.bool_(False),
        prior, mass_cw, settings, np.bool_(factorize_inactive), np.empty((0, 0, 0)), np.empty((0, 0)),
    )
    return res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7], res[8], res[9], res[10], res[11]


def _compact_core_support_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, carrier_mass, settings, factorize_inactive=True):
    mass_cw = np.require(carrier_mass, dtype=np.float64, requirements=("C", "W"))
    res = _compact_core_support_full(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, np.ones(len(use), np.bool_),
        np.bool_(True), prior, mass_cw, settings, np.bool_(factorize_inactive), np.empty((0, 0, 0)), np.empty((0, 0)),
    )
    return res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7], res[8], res[9], res[10], res[11]


@kernel(overloads="i64[1], i64[1], i8[2], b[2], f64[1], f64[1]", cache=True, nogil=True)
def support_marginals(b, core, rows, shell_flags, log_likelihood, log_prior):
    """Marginals over the support (certain founders at b) and outermost-shell weights."""
    m = len(b)
    c = len(core)
    count = len(log_likelihood)
    weight = log_likelihood + log_prior
    probability = np.exp(weight - weight.max())
    probability /= probability.sum()
    q = np.zeros(m)
    for i in range(m):
        q[i] = b[i]
    for t in range(c):
        q[core[t]] = 0.0
    shell = np.zeros(m)
    boundary = 0.0
    for row in range(count):
        outer = False
        for t in range(c):
            if rows[row, t]:
                q[core[t]] += probability[row]
            if shell_flags[row, t]:
                shell[core[t]] += probability[row]
                outer = True
        if outer:
            boundary += probability[row]
    for t in range(c):
        q[core[t]] = min(1.0, max(0.0, q[core[t]]))
    return q, shell, boundary, probability


@kernel(overloads="i64[1], i64[1], i8[2], i8[1], i64, f64[1], f64[1]", cache=True, nogil=True)
def _ball_marginals(b, core, flips, sizes, radius, log_likelihood, log_prior):
    """Ball marginals and shell masses from flip sets, O(B * radius + m)."""
    weight = log_likelihood + log_prior
    probability = np.exp(weight - weight.max())
    probability /= probability.sum()
    flipped = np.zeros(len(core))
    shell = np.zeros(len(b))
    boundary = 0.0
    for row in range(len(sizes)):
        outer = sizes[row] == radius and sizes[row] > 0
        mass = probability[row]
        for a in range(sizes[row]):
            t = flips[row, a]
            flipped[t] += mass
            if outer:
                shell[core[t]] += mass
        if outer:
            boundary += mass
    q = np.empty(len(b))
    for i in range(len(b)):
        q[i] = b[i]
    for t in range(len(core)):
        i = core[t]
        value = 1.0 - flipped[t] if b[i] else flipped[t]
        q[i] = min(1.0, max(0.0, value))
    return q, shell, boundary, probability


@kernel(overloads="i64[1], i64, i64", cache=True, inline="always", nogil=True)
def _find_sorted_i64(arr, length, target):
    lo = 0
    hi = length - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v == target:
            return mid
        if v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@kernel(overloads="i64", cache=True, inline="always", nogil=True)
def _popcount_i64(x):
    cnt = 0
    v = x
    while v > 0:
        v &= v - 1
        cnt += 1
    return cnt


@kernel(overloads="i64[1], i64, i64", cache=True, inline="always", nogil=True)
def _append_unique_mask(masks, n_centers, cm):
    """Append ``cm`` to ``masks[:n_centers]`` if absent and below capacity; return updated count."""
    if n_centers >= len(masks):
        return n_centers
    for k_i in range(n_centers):
        if masks[k_i] == cm:
            return n_centers
    masks[n_centers] = cm
    return n_centers + 1


@kernel(
    overloads=(
        f"f64[1], f64[2], f64[3], {_CORE}, f64[1], i64[1], i64[1], b[1],"
        f" i8[2], i8[1], i64, f64[1]*3, f64[2], f64, i64[2], f64[1], i64, f64[1], {_FAC}"
    ),
    cache=True, nogil=True,
)
def _symmetric_ball_marginals(
    constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior,
    b, core, active_bit, flips, sizes, radius, log_likelihood, log_prior,
    single, pair, value, cand_b, cand_vals, n_cands, settings, weights, e_norm,
):
    """Marginals over a bounded union of balls closed under complementation of the core.

    Each complementary state receives its own likelihood and prior, including any
    asymmetric evidence from the background or non-core founders.
    """
    m = len(b)
    c = len(core)
    if c > 60 or radius <= 0:
        q, shell, boundary, _ = _ball_marginals(b, core, flips, sizes, radius, log_likelihood, log_prior)
        return q, shell, boundary

    mm_nats = settings[SETTING_MULTIMODAL_NATS]
    improvement = settings[SETTING_IMPROVEMENT]
    core_pos = np.full(m, -1, np.int64)
    base_mask = np.int64(0)
    for t in range(c):
        ci = core[t]
        core_pos[ci] = t
        if b[ci]:
            base_mask |= np.int64(1) << t

    # Collect up to _MAX_BALL_CENTERS distinct qualifying core masks using whole-class admission
    # so founder-permutation invariance holds even when tied flips saturate _MAX_BALL_CENTERS.
    center_masks = np.empty(_MAX_BALL_CENTERS, np.int64)
    center_masks[0] = base_mask
    n_centers = np.int64(1)

    # 1. Qualifying local optima recorded in cand_b (whole descending score tie classes only).
    s1_masks = np.empty(max(1, n_cands), np.int64)
    s1_vals = np.empty(max(1, n_cands), np.float64)
    n_s1 = np.int64(0)
    for idx in range(n_cands):
        val_i = cand_vals[idx]
        if val_i < value - mm_nats:
            continue
        diff_mask = np.int64(0)
        outside = False
        d_core = 0
        for i in range(m):
            if cand_b[idx, i] != b[i] and active_bit[i]:
                t = core_pos[i]
                if t < 0:
                    outside = True
                    break
                diff_mask |= np.int64(1) << t
                d_core += 1
        if not outside and 1 <= d_core <= radius:
            cm = base_mask ^ diff_mask
            found_idx = -1
            for k_i in range(n_s1):
                if s1_masks[k_i] == cm:
                    found_idx = k_i
                    break
            if found_idx >= 0:
                if val_i > s1_vals[found_idx]:
                    s1_vals[found_idx] = val_i
            else:
                s1_masks[n_s1] = cm
                s1_vals[n_s1] = val_i
                n_s1 += 1
    if n_s1 > 0:
        s1_order = np.argsort(-s1_vals[:n_s1], kind="mergesort")
        pos = 0
        while pos < n_s1:
            cls_end = pos + 1
            while cls_end < n_s1 and (s1_vals[s1_order[cls_end - 1]] - s1_vals[s1_order[cls_end]]) <= improvement:
                cls_end += 1
            cls_size = cls_end - pos
            if n_centers + cls_size > _MAX_BALL_CENTERS:
                break
            for p_i in range(pos, cls_end):
                center_masks[n_centers] = s1_masks[s1_order[p_i]]
                n_centers += 1
            pos = cls_end

    # 2a. Exact single-bit ties (|single[ci]| <= improvement): admit whole class or none.
    s2a_masks = np.empty(max(1, c), np.int64)
    n_s2a = np.int64(0)
    omitted_tie_founder = np.zeros(m, np.bool_)
    any_omitted_tie = False
    for t in range(c):
        if single[core[t]] >= -improvement:
            cm = base_mask ^ (np.int64(1) << t)
            seen = False
            for k_i in range(n_centers):
                if center_masks[k_i] == cm:
                    seen = True
                    break
            if not seen:
                s2a_masks[n_s2a] = cm
                n_s2a += 1
    if n_s2a > 0:
        if n_centers + n_s2a <= _MAX_BALL_CENTERS:
            for k_i in range(n_s2a):
                center_masks[n_centers] = s2a_masks[k_i]
                n_centers += 1
        else:
            any_omitted_tie = True
            for t in range(c):
                if single[core[t]] >= -improvement:
                    omitted_tie_founder[core[t]] = True

    # 2b. Barrier-separated exact pair ties in core: admit whole class or none (conservatively guard shell if radius < 2).
    s2b_masks = np.empty(_MAX_BALL_CENTERS, np.int64)
    n_s2b = np.int64(0)
    pair_overflow = False
    for t1 in range(c):
        i1 = core[t1]
        if single[i1] >= -improvement:
            continue
        for t2 in range(t1 + 1, c):
            i2 = core[t2]
            if single[i2] < -improvement and pair[i1, i2] >= -improvement:
                cm = base_mask ^ (np.int64(1) << t1) ^ (np.int64(1) << t2)
                seen = False
                for k_i in range(n_centers):
                    if center_masks[k_i] == cm:
                        seen = True
                        break
                if not seen:
                    if n_centers + n_s2b < _MAX_BALL_CENTERS:
                        s2b_masks[n_s2b] = cm
                    else:
                        pair_overflow = True
                    n_s2b += 1
    if n_s2b > 0 and not pair_overflow:
        for k_i in range(n_s2b):
            center_masks[n_centers] = s2b_masks[k_i]
            n_centers += 1
    elif pair_overflow and radius < 2:
        any_omitted_tie = True
        for t1 in range(c):
            i1 = core[t1]
            if single[i1] >= -improvement:
                continue
            for t2 in range(t1 + 1, c):
                i2 = core[t2]
                if single[i2] < -improvement and pair[i1, i2] >= -improvement:
                    omitted_tie_founder[i1] = True
                    omitted_tie_founder[i2] = True

    # 3. Disjoint-XOR closure for independent tied pairs/bits within radius (whole-wave admission).
    n = len(use)
    b_cur = b.copy()
    base_tmp = np.zeros(n)
    field_tmp = np.zeros((n, m))
    wave_masks = np.empty(_MAX_BALL_CENTERS, np.int64)
    while n_centers < _MAX_BALL_CENTERS:
        n_wave = np.int64(0)
        wave_overflow = False
        for p_idx in range(1, n_centers):
            dp = center_masks[p_idx] ^ base_mask
            for q_idx in range(1, p_idx):
                dq = center_masks[q_idx] ^ base_mask
                if (dp & dq) != 0:
                    continue
                d_comb = dp | dq
                if _popcount_i64(d_comb) > radius:
                    continue
                cm = base_mask ^ d_comb
                seen = False
                for k_i in range(n_centers):
                    if center_masks[k_i] == cm:
                        seen = True
                        break
                if not seen:
                    for k_i in range(n_wave):
                        if wave_masks[k_i] == cm:
                            seen = True
                            break
                if not seen:
                    for t in range(c):
                        b_cur[core[t]] = (cm >> t) & 1
                    _local_fields_impl(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, b_cur, base_tmp, field_tmp, weights, e_norm)
                    if _log_posterior(base_tmp, use, prior, b_cur) >= value - mm_nats:
                        if n_centers + n_wave < _MAX_BALL_CENTERS:
                            wave_masks[n_wave] = cm
                            n_wave += 1
                        else:
                            wave_overflow = True
                            break
            if wave_overflow:
                break
        if wave_overflow or n_wave == 0:
            break
        for k_i in range(n_wave):
            center_masks[n_centers] = wave_masks[k_i]
            n_centers += 1

    # A cap on the original centres must never truncate a complementary pair.
    # Pair after selection, even for a lone centre or a distant complement.
    # B(c,R) maps exactly to B(~c,R), so deduplication also preserves symmetry.
    paired = np.empty(2 * n_centers, np.int64)
    paired[:n_centers] = center_masks[:n_centers]
    all_bits = (np.int64(1) << c) - 1
    for i in range(n_centers):
        n_centers = _append_unique_mask(paired, n_centers, all_bits ^ center_masks[i])
    center_masks = paired

    # Enumerate union U = union_k B(center_k, radius) via exact core bitmasks.
    count = len(sizes)
    flip_masks = np.zeros(count, np.int64)
    for cfg in range(1, count):
        fm = np.int64(0)
        for a in range(sizes[cfg]):
            fm |= np.int64(1) << np.int64(flips[cfg, a])
        flip_masks[cfg] = fm

    total_rows = n_centers * count
    all_masks = np.empty(total_rows, np.int64)
    all_lw = np.empty(total_rows, np.float64)
    all_dist = np.empty(total_rows, np.int8)
    for cfg in range(count):
        all_masks[cfg] = base_mask ^ flip_masks[cfg]
        all_lw[cfg] = log_likelihood[cfg] + log_prior[cfg]
        all_dist[cfg] = sizes[cfg]

    ll_tmp = np.empty(count)
    lp_tmp = np.empty(count)
    for k_i in range(1, n_centers):
        cm = center_masks[k_i]
        for t in range(c):
            b_cur[core[t]] = (cm >> t) & 1
        _local_fields_impl(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, b_cur, base_tmp, field_tmp, weights, e_norm)
        _ball_weights_impl(
            couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded,
            prior, b_cur, core, flips, sizes, base_tmp, field_tmp, ll_tmp, lp_tmp, weights, e_norm,
        )
        centre_ll = 0.0
        for sample in range(n):
            if use[sample]:
                centre_ll += math.log(max(base_tmp[sample], _TINY))
        lp_abs = _ball_log_prior(b_cur, core, flips, sizes, prior)
        off = k_i * count
        for cfg in range(count):
            all_masks[off + cfg] = cm ^ flip_masks[cfg]
            all_lw[off + cfg] = centre_ll + ll_tmp[cfg] + lp_abs[cfg]
            all_dist[off + cfg] = sizes[cfg]

    order = np.argsort(all_masks, kind="mergesort")
    u_masks = np.empty(total_rows, np.int64)
    u_lw = np.empty(total_rows, np.float64)
    u_dist = np.empty(total_rows, np.int8)
    u_cnt = 0
    idx0 = order[0]
    cur_m = all_masks[idx0]
    cur_lw = all_lw[idx0]
    cur_d = all_dist[idx0]
    for pos in range(1, total_rows):
        idx = order[pos]
        mk = all_masks[idx]
        if mk == cur_m:
            d = all_dist[idx]
            if d < cur_d:
                cur_d = d
                cur_lw = all_lw[idx]
        else:
            u_masks[u_cnt] = cur_m
            u_lw[u_cnt] = cur_lw
            u_dist[u_cnt] = cur_d
            u_cnt += 1
            cur_m = mk
            cur_lw = all_lw[idx]
            cur_d = all_dist[idx]
    u_masks[u_cnt] = cur_m
    u_lw[u_cnt] = cur_lw
    u_dist[u_cnt] = cur_d
    u_cnt += 1

    max_lw = u_lw[0]
    for u in range(1, u_cnt):
        if u_lw[u] > max_lw:
            max_lw = u_lw[u]
    probs = np.empty(u_cnt, np.float64)
    z_sum = 0.0
    for u in range(u_cnt):
        pv = math.exp(u_lw[u] - max_lw)
        probs[u] = pv
        z_sum += pv
    inv_z = 1.0 / z_sum
    q = np.empty(m, np.float64)
    for i in range(m):
        q[i] = float(b[i])
    for t in range(c):
        q[core[t]] = 0.0
    shell = np.zeros(m, np.float64)
    boundary = 0.0
    nb_idx = np.empty(c, np.int64)
    for u in range(u_cnt):
        p_u = probs[u] * inv_z
        mk = u_masks[u]
        is_r = radius > 0 and u_dist[u] == radius
        on_bnd = False
        for t in range(c):
            bit = np.int64(1) << t
            if (mk & bit) != 0:
                q[core[t]] += p_u
            if is_r:
                nb = _find_sorted_i64(u_masks, u_cnt, mk ^ bit)
                nb_idx[t] = nb
                if nb < 0:
                    on_bnd = True
        if on_bnd:
            boundary += p_u
            for t in range(c):
                nb = nb_idx[t]
                if nb >= 0 and u_dist[nb] < radius:
                    shell[core[t]] += p_u
    for t in range(c):
        q[core[t]] = min(1.0, max(0.0, q[core[t]]))
    if any_omitted_tie:
        for i in range(m):
            if omitted_tie_founder[i]:
                if shell[i] < 0.5:
                    shell[i] = 0.5
                if boundary < 0.5:
                    boundary = 0.5
    return q, shell, boundary


@kernel(overloads=_fb("f64[1]"), cache=True, nogil=True)
def site_release_marginals(gl, observed, weights, cohort, settings):
    """Per-founder posterior ALT probability, carrier count/mass, ball shell, diagnostics, boundary, inside."""
    k = weights.shape[1] - 1
    half_band = settings[SETTING_HALF_BAND]
    info: np.ndarray = np.zeros(INFO_FIELDS, np.int64)
    if k <= settings[SETTING_EXACT_BITS]:
        q, count, mass, _, inside = _exact_feedback(gl, observed, weights, cohort, half_band)
        info[INFO_METHOD] = METHOD_CUBE
        info[INFO_CORE] = -1
        return q, count, mass, np.zeros(k), info, 0.0, inside
    constants, unaries, couplings, use, sample_guarded, any_guarded, count, mass, inside = _feedback_quadratics_and_guard(
        gl, observed, weights, cohort, half_band
    )
    prior = np.zeros(k)
    if any_guarded:
        c0, u_pos, e_norm, scales = _feedback_positive_terms_factorized(gl, observed, weights, cohort, sample_guarded)
        p_pos = np.empty((0, 0, 0, 0))
    else:
        c0, u_pos, p_pos, scales = _empty_guard()
        e_norm = np.empty((0, 0))
    (
        b, core, rows, flips, sizes, log_likelihood, log_prior, _, _, info, active_bit, multimodal_bits,
        single, pair, value, cand_b, cand_vals, n_cands,
    ) = _compact_core_support_full(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(any_guarded),
        prior, mass, settings, np.bool_(True), weights, e_norm,
    )
    if info[INFO_METHOD] == METHOD_CORE_BALL:
        q, shell, boundary = _symmetric_ball_marginals(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(any_guarded),
            prior, b, core, active_bit, flips, sizes, info[INFO_RADIUS], log_likelihood, log_prior,
            single, pair, value, cand_b, cand_vals, n_cands, settings, weights, e_norm,
        )
    else:
        q, shell, boundary, _ = support_marginals(b, core, rows, np.zeros(rows.shape, np.bool_), log_likelihood, log_prior)
    for i in range(k):
        if not active_bit[i]:
            q[i] = _logistic(prior[i])
            shell[i] = 0.0
        elif multimodal_bits[i]:
            q[i] = 0.5
            shell[i] = 0.0
    return q, count, mass, shell, info, boundary, inside


@kernel(overloads="f64*3, f64[1]", cache=True, nogil=True)
def guard_withholds(q: float, shell: float, threshold: float, settings: np.ndarray) -> bool:
    """Ball shell guard: a release at ``threshold`` within SITE_SHELL_GUARD x shell of it."""
    if shell <= 0.0:
        return False
    guard = settings[SETTING_SHELL_GUARD]
    if q >= threshold:
        return q - guard * shell < threshold
    if 1.0 - q >= threshold:
        return (1.0 - q) - guard * shell < threshold
    return False


SUMMARY_FIELDS = (
    "core_cube_sites",
    "core_ball_sites",
    "bp_nonconverged",
    "ascent_backstop_hits",
    "recentre_backstop_hits",
    "complement_mode_sites",
    "multimodal_abstained",
)


def summarize_sites(
    info: np.ndarray, boundary: np.ndarray, withheld: np.ndarray
) -> dict[str, int | float | dict[int, int]]:
    """Per-component report of a context refit (sites by method, core sizes, backstops)."""
    info = np.asarray(info, dtype=np.int64)
    method = info[INFO_METHOD]
    core = info[INFO_CORE][method != METHOD_CUBE]
    ball = method == METHOD_CORE_BALL
    if core.size == 0:
        core_hist: dict[int, int] = {}
    else:
        lo_c = int(core.min())
        hi_c = int(core.max())
        if lo_c >= 0 and hi_c <= max(int(core.size), 65536):
            counts = np.bincount(core)
            core_hist = {int(size): int(counts[size]) for size in np.flatnonzero(counts)}
        else:
            sizes, counts = np.unique(core, return_counts=True)
            core_hist = {int(size): int(count) for size, count in zip(sizes, counts, strict=False)}
    return dict(
        cube_sites=int(np.sum(method == METHOD_CUBE)),
        core_cube_sites=int(np.sum(method == METHOD_CORE_CUBE)),
        core_ball_sites=int(np.sum(ball)),
        core_size_histogram=core_hist,
        bp_nonconverged=int(np.sum(info[INFO_BP_NONCONVERGED])),
        ascent_backstop_hits=int(np.sum(info[INFO_ASCENT_BACKSTOP])),
        recentre_backstop_hits=int(np.sum(info[INFO_RECENTRE_BACKSTOP])),
        complement_mode_sites=int(np.sum(info[INFO_COMPLEMENT_MODE])),
        multimodal_abstained=int(np.sum(info[INFO_MULTIMODAL])),
        guard_withheld=int(np.sum(withheld)),
        maximum_ball_boundary_mass=float(np.max(boundary[ball])) if np.any(ball) else 0.0,
    )


__all__ = [
    "FEEDBACK_UNIFORM_TOLERANCE",
    "INFO_ASCENT_BACKSTOP",
    "INFO_ASCENT_STEPS",
    "INFO_BP_NONCONVERGED",
    "INFO_COMPLEMENT_MODE",
    "INFO_CORE",
    "INFO_FIELDS",
    "INFO_METHOD",
    "INFO_MULTIMODAL",
    "INFO_RADIUS",
    "INFO_RECENTRES",
    "INFO_RECENTRE_BACKSTOP",
    "MAX_EXACT_BITS",
    "METHOD_CORE_BALL",
    "METHOD_CORE_CUBE",
    "METHOD_CUBE",
    "SETTING_ASCENT_BACKSTOP",
    "SETTING_BALL_CONFIGURATIONS",
    "SETTING_BALL_MINIMUM_RADIUS",
    "SETTING_BP_DAMPING",
    "SETTING_BP_ITERATIONS",
    "SETTING_BP_TOLERANCE",
    "SETTING_CERTAIN_NATS",
    "SETTING_EXACT_BITS",
    "SETTING_HALF_BAND",
    "SETTING_IMPROVEMENT",
    "SETTING_RECENTRE_BACKSTOP",
    "SETTING_REVERSE",
    "SETTING_MULTIMODAL_NATS",
    "SETTING_SHELL_GUARD",
    "SITE_ASCENT_BACKSTOP",
    "SITE_BALL_CONFIGURATIONS",
    "SITE_BALL_MINIMUM_RADIUS",
    "SITE_BP_DAMPING",
    "SITE_BP_ITERATIONS",
    "SITE_BP_TOLERANCE",
    "SITE_CERTAIN_NATS",
    "SITE_HALF_BAND",
    "SITE_IMPROVEMENT",
    "SITE_RECENTRE_BACKSTOP",
    "SITE_SHELL_GUARD",
    "SUMMARY_FIELDS",
    "SitePosteriorParameters",
    "TINY_LIKELIHOOD",
    "ball_radius",
    "guard_withholds",
    "settings",
    "site_release_marginals",
    "summarize_sites",
    "support_marginals",
]
