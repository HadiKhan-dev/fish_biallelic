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
    SITE_BASIN_DROP_NATS,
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
# Minimum local 1- or 2-bit flip gain (nats) for a small active component to be barrier-free (F3 / D05-14).
_SOFT_COMPONENT_GAIN_NATS = 2.0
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


# Smooth GL spread ramp width and carrier-support ramp width (D05-24).
_FEEDBACK_SPREAD_SCALE = 1e-6  # C^1 smoothstep on [0, 1e-6]: exact 0 at flat GL, exact 1 for spread >= 1e-6
_SUPPORT_RAMP_WIDTH = 0.05  # C^1 smoothstep above 0.5 + half_band eliminating integer +-1 support cliff


@kernel(overloads="f64[1]:A|f64[1], f64[1]", cache=True, nogil=True)
def _feedback_evidence(gl, e):
    """e = gl / sum(gl) (in place); False when the sample is uninformative (no mass or flat evidence)."""
    total = gl.sum()
    if total <= 0:
        return False
    for genotype in range(3):
        e[genotype] = gl[genotype] / total
    return not np.max(e) - np.min(e) < FEEDBACK_UNIFORM_TOLERANCE


@kernel(overloads="f64[1]:A|f64[1], f64[1]", cache=True, nogil=True)
def _feedback_evidence_weight(gl, e):
    """e = gl / sum(gl) (in place); return C^1 smooth spread weight in [0, 1] (D05-24a).

    Exact 0.0 on zero/flat GLs (max(e) == min(e)), smooth on (0, 1e-6), exact 1.0 on real informative
    GLs (spread >= 1e-6), eliminating the discontinuous 1e-12 drop in carried_mass and support.
    """
    total = gl.sum()
    if total <= 0.0:
        return 0.0
    for genotype in range(3):
        e[genotype] = gl[genotype] / total
    e_max = e[0] if e[0] > e[1] else e[1]
    if e[2] > e_max:
        e_max = e[2]
    e_min = e[0] if e[0] < e[1] else e[1]
    if e[2] < e_min:
        e_min = e[2]
    spread = e_max - e_min
    if spread <= 0.0:
        return 0.0
    u = spread / _FEEDBACK_SPREAD_SCALE
    return 1.0 if u >= 1.0 else u * u * (3.0 - 2.0 * u)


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


@kernel(overloads="f64[2], i64, f64[1], f64[1], f64, f64", cache=True, nogil=True)
def _carrier_support_weighted(w, k, support, carried_mass, half_band, weight):
    """Smooth GL-weighted carrier support and mass of each founder from one sample's pair weights (D05-24)."""
    inside = 0
    lo_c = 0.5 + half_band
    lo_in = 0.5 - half_band
    for i in range(k):
        carried = w[i, :].sum() + w[:, i].sum() - w[i, i]
        carried_mass[i] += weight * carried
        if carried > lo_c:
            u = (carried - lo_c) / _SUPPORT_RAMP_WIDTH
            s_w = 1.0 if u >= 1.0 else u * u * (3.0 - 2.0 * u)
            support[i] += weight * s_w
        elif carried >= lo_in:
            inside += 1
    return inside


@kernel(overloads="f64[2], i64, f64[1], f64[1], f64", cache=True, nogil=True)
def _carrier_support(w, k, support, carried_mass, half_band):
    """Carrier support of each founder from one sample's pair weights (in place)."""
    return _carrier_support_weighted(w, k, support, carried_mass, half_band, 1.0)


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
    u_r = np.empty((k, 2))
    p_r = np.zeros((k, k, 3))
    pos_vals = np.empty(count)
    half = max(1, count >> 1)
    d0 = np.empty(half)
    d1 = np.empty(half)
    inside = 0
    for sample in range(n):
        if not observed[sample]:
            continue
        w_gl = _feedback_evidence_weight(gl[sample], e)
        if not (w_gl > 0.0):
            continue
        w = weights[sample]
        unary = np.zeros(k)
        coupling = np.zeros((k, k))
        q0, q2 = cohort[sample, 0], cohort[sample, 1]
        constant = _feedback_quadratic(e, w, q0, q2, fixed, bit_index, unary, coupling)
        inside += _carrier_support_weighted(w, k, support, carried_mass, half_band, w_gl)
        values = quadratic_values(constant, unary, coupling)
        w_sum = 0.0
        for i in range(s):
            for j in range(s):
                w_sum += w[i, j]
        guard = POLYNOMIAL_CANCELLATION * max(e[0], e[1], e[2]) * w_sum
        need_pos = False
        for code in range(count):
            if values[code] < guard:
                need_pos = True
                break
        if need_pos:
            q1 = max(0.0, 1.0 - q0 - q2)
            q_bg = q2 + 0.5 * q1
            f0 = (1.0 - q_bg) * e[0] + q_bg * e[1]
            f1 = (1.0 - q_bg) * e[1] + q_bg * e[2]
            c0_s = w[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2])
            for i in range(k):
                bg_m = w[i, k] + w[k, i]
                u_r[i, 0] = bg_m * f0 + w[i, i] * e[0]
                u_r[i, 1] = bg_m * f1 + w[i, i] * e[2]
                for j in range(i + 1, k):
                    pm = w[i, j] + w[j, i]
                    p_r[i, j, 0] = pm * e[0]
                    p_r[i, j, 1] = pm * e[1]
                    p_r[i, j, 2] = pm * e[2]
            _positive_quadratic_values(c0_s, u_r, p_r, pos_vals, d0, d1)
            for code in range(count):
                value = values[code]
                if value < guard:
                    value = pos_vals[code]
                log_joint[code] += np.log(max(value, _TINY))
        else:
            for code in range(count):
                log_joint[code] += np.log(max(values[code], _TINY))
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
        if not observed[sample]:
            continue
        w_gl = _feedback_evidence_weight(gl[sample], e)
        if not (w_gl > 0.0):
            continue
        use[sample] = True
        lo = min(e[0], e[1], e[2])
        hi = max(e[0], e[1], e[2])
        if lo < POLYNOMIAL_CANCELLATION * hi:
            sample_guarded[sample] = True
            any_guarded = True
        w = weights[sample]
        constants[sample] = _feedback_quadratic(e, w, cohort[sample, 0], cohort[sample, 1], fixed, bit_index, unaries[sample], couplings[sample])
        inside += _carrier_support_weighted(w, k, support, carried_mass, half_band, w_gl)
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
    """Unified damped loopy BP with per-sample active-founder sparsity, sparse guarded positive/LSE fallback,
    and symmetric oscillation damping + limit-cycle early stop (A15-13, A15-15, F081/F083).
    """
    n, m = unaries.shape
    damping = settings[SETTING_BP_DAMPING]
    tolerance = settings[SETTING_BP_TOLERANCE]
    message = np.zeros((n, m))
    total = prior.copy()
    belief = np.full(m, 0.5)
    incoming = np.zeros(m)
    field = np.empty(m)
    max_pairs = m * (m - 1) // 2
    use_fac = p_pos.shape[0] == 0 and e_norm.shape[0] > 0

    # Precompute per-sample active founders once (O(N m^2) upfront vs O(iters * N m^2) dense loops).
    act_idx = np.empty((n, max(1, m)), np.int32)
    act_len = np.zeros(n, np.int64)
    for sample in range(n):
        if not use[sample]:
            continue
        use_g = guarded and sample_guarded[sample]
        cnt = 0
        for j in range(m):
            active = unaries[sample, j] != 0.0
            if not active and use_g:
                if u_pos[sample, j, 0] > 0.0 or u_pos[sample, j, 1] > 0.0:
                    active = True
            if not active:
                for other in range(m):
                    if other != j and couplings[sample, j, other] != 0.0:
                        active = True
                        break
            if not active and use_g:
                if use_fac:
                    w = weights[sample]
                    for other in range(m):
                        if other != j and (w[j, other] + w[other, j]) > 0.0:
                            active = True
                            break
                else:
                    for other in range(m):
                        if other == j:
                            continue
                        lo_p, hi_p = (j, other) if j < other else (other, j)
                        if (
                            p_pos[sample, lo_p, hi_p, 0] > 0.0
                            or p_pos[sample, lo_p, hi_p, 1] > 0.0
                            or p_pos[sample, lo_p, hi_p, 2] > 0.0
                        ):
                            active = True
                            break
            if active:
                act_idx[sample, cnt] = j
                cnt += 1
        act_len[sample] = cnt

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
    max_iters = int(settings[SETTING_BP_ITERATIONS])
    cur_damping = damping
    best_raw = np.inf
    prev_raw = np.inf
    stale = 0
    escalated = False
    for iteration in range(max_iters):
        iterations = iteration + 1
        raw_largest = 0.0
        updated = prior.copy()
        for sample in range(n):
            al = act_len[sample]
            if al == 0:
                continue
            # Freeze all incoming odds for active founders before overwriting any outgoing message.
            for aj in range(al):
                j = np.int64(act_idx[sample, aj])
                incoming[j] = total[j] - message[sample, j]
                belief[j] = _logistic(incoming[j])
            linear = 0.0
            for aj in range(al):
                j = np.int64(act_idx[sample, aj])
                linear += unaries[sample, j] * belief[j]
            pairwise = 0.0
            for aj in range(al):
                j = np.int64(act_idx[sample, aj])
                acc = 0.0
                for ak in range(al):
                    if ak != aj:
                        other = np.int64(act_idx[sample, ak])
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
            for ai in range(al):
                i = np.int64(act_idx[sample, ai])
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
                    if not sample_meta_ready[sample]:
                        min_pos = np.inf
                        c0_s = c0[sample]
                        if c0_s > 0.0 and c0_s < min_pos:
                            min_pos = c0_s
                        cnt_p = 0
                        for aj in range(al):
                            j = np.int64(act_idx[sample, aj])
                            u0 = u_pos[sample, j, 0]
                            u1 = u_pos[sample, j, 1]
                            if u0 > 0.0 and u0 < min_pos:
                                min_pos = u0
                            if u1 > 0.0 and u1 < min_pos:
                                min_pos = u1
                            for ak in range(aj + 1, al):
                                k_idx = np.int64(act_idx[sample, ak])
                                if use_fac:
                                    pm = weights[sample, j, k_idx] + weights[sample, k_idx, j]
                                    p0 = pm * e_norm[sample, 0]
                                    p1 = pm * e_norm[sample, 1]
                                    p2 = pm * e_norm[sample, 2]
                                else:
                                    p0 = p_pos[sample, j, k_idx, 0]
                                    p1 = p_pos[sample, j, k_idx, 1]
                                    p2 = p_pos[sample, j, k_idx, 2]
                                if p0 > 0.0 or p1 > 0.0 or p2 > 0.0:
                                    if p0 > 0.0 and p0 < min_pos:
                                        min_pos = p0
                                    if p1 > 0.0 and p1 < min_pos:
                                        min_pos = p1
                                    if p2 > 0.0 and p2 < min_pos:
                                        min_pos = p2
                                    if cnt_p < m:
                                        nz_pa[sample, cnt_p] = j
                                        nz_pb[sample, cnt_p] = k_idx
                                    cnt_p += 1
                        nz_p_len[sample] = cnt_p
                        sample_lin_ok[sample] = (min_pos >= 1e-50) and (scales[sample] <= 1e100)
                        sample_meta_ready[sample] = True
                    n_sp = nz_p_len[sample]
                    use_sparse = n_sp <= m
                    if use_fac and not use_sparse and not have_p_s:
                        _fill_pos_pair_sample(weights[sample], e_norm[sample], m, p_tmp)
                        have_p_s = True
                    p_s = p_tmp if use_fac else p_pos[sample]
                    if not have_iter_pos:
                        max_abs_x = 0.0
                        for aj in range(al):
                            j = np.int64(act_idx[sample, aj])
                            ax = abs(incoming[j])
                            if ax > max_abs_x:
                                max_abs_x = ax
                        use_lin_pos = sample_lin_ok[sample] and (max_abs_x <= 250.0)
                        if use_lin_pos:
                            if use_sparse:
                                pref_ul[0] = 0.0
                                for aj in range(al):
                                    j = np.int64(act_idx[sample, aj])
                                    qj = _logistic(-incoming[j])
                                    q_bel[j] = qj
                                    eu = qj * u_pos[sample, j, 0] + belief[j] * u_pos[sample, j, 1]
                                    eu_lin[aj] = eu
                                    pref_ul[aj + 1] = pref_ul[aj] + eu
                                suff_ul[al] = 0.0
                                for aj in range(al - 1, -1, -1):
                                    suff_ul[aj] = suff_ul[aj + 1] + eu_lin[aj]
                                e0 = e_norm[sample, 0] if use_fac else 0.0
                                e1 = e_norm[sample, 1] if use_fac else 0.0
                                e2 = e_norm[sample, 2] if use_fac else 0.0
                                for e_i in range(n_sp):
                                    ja = np.int64(nz_pa[sample, e_i])
                                    kb = np.int64(nz_pb[sample, e_i])
                                    pj, qj = belief[ja], q_bel[ja]
                                    pk, qk = belief[kb], q_bel[kb]
                                    if use_fac:
                                        pm = weights[sample, ja, kb] + weights[sample, kb, ja]
                                        p0, p1, p2 = pm * e0, pm * e1, pm * e2
                                    else:
                                        p0 = p_s[ja, kb, 0]
                                        p1 = p_s[ja, kb, 1]
                                        p2 = p_s[ja, kb, 2]
                                    ep_sp[e_i] = (qj * qk) * p0 + (qj * pk + pj * qk) * p1 + (pj * pk) * p2
                            else:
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
                                for j in range(m):
                                    pj, qj = belief[j], q_bel[j]
                                    for k_idx in range(j + 1, m):
                                        pk, qk = belief[k_idx], q_bel[k_idx]
                                        ep_lin[j, k_idx] = (
                                            (qj * qk) * p_s[j, k_idx, 0]
                                            + (qj * pk + pj * qk) * p_s[j, k_idx, 1]
                                            + (pj * pk) * p_s[j, k_idx, 2]
                                        )
                                tri_left_l[0] = 0.0
                                if m > 0:
                                    tri_left_l[1] = 0.0
                                for k_idx in range(1, m):
                                    col_s = 0.0
                                    for j in range(k_idx):
                                        col_s += ep_lin[j, k_idx]
                                    tri_left_l[k_idx + 1] = tri_left_l[k_idx] + col_s
                                tri_right_l[m] = 0.0
                                if m > 0:
                                    tri_right_l[m - 1] = 0.0
                                for j in range(m - 2, -1, -1):
                                    r_acc = 0.0
                                    row_suff_l[j, m] = 0.0
                                    for k_idx in range(m - 1, j, -1):
                                        r_acc += ep_lin[j, k_idx]
                                        row_suff_l[j, k_idx] = r_acc
                                    tri_right_l[j] = tri_right_l[j + 1] + r_acc
                        else:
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
                            if use_sparse:
                                pref_u[0] = -np.inf
                                for aj in range(al):
                                    j = np.int64(act_idx[sample, aj])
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
                                    log_eu[aj] = eu
                                    pref_u[aj + 1] = _lse2(pref_u[aj], eu)
                                suff_u[al] = -np.inf
                                for aj in range(al - 1, -1, -1):
                                    suff_u[aj] = _lse2(suff_u[aj + 1], log_eu[aj])
                                e0 = e_norm[sample, 0] if use_fac else 0.0
                                e1 = e_norm[sample, 1] if use_fac else 0.0
                                e2 = e_norm[sample, 2] if use_fac else 0.0
                                for e_i in range(n_sp):
                                    ja = np.int64(nz_pa[sample, e_i])
                                    kb = np.int64(nz_pb[sample, e_i])
                                    if use_fac:
                                        pm = weights[sample, ja, kb] + weights[sample, kb, ja]
                                        p0, p1, p2 = pm * e0, pm * e1, pm * e2
                                    else:
                                        p0 = p_s[ja, kb, 0]
                                        p1 = p_s[ja, kb, 1]
                                        p2 = p_s[ja, kb, 2]
                                    lp0 = math.log(p0) if p0 > 0.0 else -np.inf
                                    lp1 = math.log(p1) if p1 > 0.0 else -np.inf
                                    lp2 = math.log(p2) if p2 > 0.0 else -np.inf
                                    log_p_pair[ja, kb, 0] = lp0
                                    log_p_pair[ja, kb, 1] = lp1
                                    log_p_pair[ja, kb, 2] = lp2
                                    log_ep_sp[e_i] = _log_pair_ev(log_p[ja], log_q[ja], log_p[kb], log_q[kb], lp0, lp1, lp2)
                            else:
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
                                for j in range(m):
                                    lpj, lqj = log_p[j], log_q[j]
                                    for k_idx in range(j + 1, m):
                                        p0 = p_s[j, k_idx, 0]
                                        p1 = p_s[j, k_idx, 1]
                                        p2 = p_s[j, k_idx, 2]
                                        lp0 = math.log(p0) if p0 > 0.0 else -np.inf
                                        lp1 = math.log(p1) if p1 > 0.0 else -np.inf
                                        lp2 = math.log(p2) if p2 > 0.0 else -np.inf
                                        log_p_pair[j, k_idx, 0] = lp0
                                        log_p_pair[j, k_idx, 1] = lp1
                                        log_p_pair[j, k_idx, 2] = lp2
                                        log_ep[j, k_idx] = _log_pair_ev(lpj, lqj, log_p[k_idx], log_q[k_idx], lp0, lp1, lp2)
                                tri_left[0] = -np.inf
                                if m > 0:
                                    tri_left[1] = -np.inf
                                for k_idx in range(1, m):
                                    col_lse = -np.inf
                                    for j in range(k_idx):
                                        col_lse = _lse2(col_lse, log_ep[j, k_idx])
                                    tri_left[k_idx + 1] = _lse2(tri_left[k_idx], col_lse)
                                tri_right[m] = -np.inf
                                if m > 0:
                                    tri_right[m - 1] = -np.inf
                                for j in range(m - 2, -1, -1):
                                    r_acc = -np.inf
                                    row_suff[j, m] = -np.inf
                                    for k_idx in range(m - 1, j, -1):
                                        r_acc = _lse2(r_acc, log_ep[j, k_idx])
                                        row_suff[j, k_idx] = r_acc
                                    tri_right[j] = _lse2(tri_right[j + 1], r_acc)
                        have_iter_pos = True

                    if use_lin_pos:
                        if use_sparse:
                            base_i = c0[sample] + pref_ul[ai] + suff_ul[ai + 1]
                            v0 = base_i + u_pos[sample, i, 0]
                            v1 = base_i + u_pos[sample, i, 1]
                            e0 = e_norm[sample, 0] if use_fac else 0.0
                            e1 = e_norm[sample, 1] if use_fac else 0.0
                            e2 = e_norm[sample, 2] if use_fac else 0.0
                            for e_i in range(n_sp):
                                ja = np.int64(nz_pa[sample, e_i])
                                kb = np.int64(nz_pb[sample, e_i])
                                if ja != i and kb != i:
                                    v0 += ep_sp[e_i]
                                    v1 += ep_sp[e_i]
                                else:
                                    other = kb if ja == i else ja
                                    if use_fac:
                                        pm = weights[sample, ja, kb] + weights[sample, kb, ja]
                                        p0, p1, p2 = pm * e0, pm * e1, pm * e2
                                    else:
                                        p0 = p_s[ja, kb, 0]
                                        p1 = p_s[ja, kb, 1]
                                        p2 = p_s[ja, kb, 2]
                                    v0 += q_bel[other] * p0 + belief[other] * p1
                                    v1 += q_bel[other] * p1 + belief[other] * p2
                        else:
                            base_i = c0[sample] + pref_ul[i] + suff_ul[i + 1]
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
                                lo_p, hi_p = (i, j) if i < j else (j, i)
                                v0 += q_bel[j] * p_s[lo_p, hi_p, 0] + belief[j] * p_s[lo_p, hi_p, 1]
                                v1 += q_bel[j] * p_s[lo_p, hi_p, 1] + belief[j] * p_s[lo_p, hi_p, 2]
                        value = math.log(max(v1, _TINY)) - math.log(max(v0, _TINY))
                    else:
                        if use_sparse:
                            base_i = _lse2(log_c0, _lse2(pref_u[ai], suff_u[ai + 1]))
                        else:
                            base_i = _lse2(log_c0, _lse2(pref_u[i], suff_u[i + 1]))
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
                            for e_i in range(n_sp):
                                ja = np.int64(nz_pa[sample, e_i])
                                kb = np.int64(nz_pb[sample, e_i])
                                if ja != i and kb != i:
                                    tep = log_ep_sp[e_i]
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
                                lo_p, hi_p = (i, j) if i < j else (j, i)
                                m0, s0, m1, s1 = _accum_log_pair_msg(
                                    log_p_pair[lo_p, hi_p, 0], log_p_pair[lo_p, hi_p, 1],
                                    log_p_pair[lo_p, hi_p, 2], log_p[j], log_q[j], m0, s0, m1, s1,
                                )
                        v0 = m0 + math.log(s0) if s0 > 0.0 else _LOG_TINY
                        v1 = m1 + math.log(s1) if s1 > 0.0 else _LOG_TINY
                        log_abs = v0 if v0 > _LOG_TINY else _LOG_TINY
                        log_pres = v1 if v1 > _LOG_TINY else _LOG_TINY
                        value = log_pres - log_abs
                else:
                    value = math.log(max(present, _TINY)) - math.log(max(absent, _TINY))
                old_msg = message[sample, i]
                raw_change = abs(value - old_msg)
                if raw_change > raw_largest:
                    raw_largest = raw_change
                value = cur_damping * old_msg + (1.0 - cur_damping) * value
                message[sample, i] = value
                updated[i] += value
        total = updated
        if (1.0 - damping) * raw_largest < tolerance:
            converged = True
            break
        if iteration >= 40:
            if raw_largest < 0.95 * best_raw:
                best_raw = raw_largest
                stale = 0
            elif raw_largest >= prev_raw * (1.0 - 1e-4):
                stale += 1
                if not escalated and stale >= 12:
                    cur_damping = 0.5 * (1.0 + cur_damping)
                    escalated = True
                    stale = 0
                    best_raw = raw_largest
                elif escalated and stale >= 20:
                    break
        prev_raw = raw_largest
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


@kernel(overloads="f64[2], f64[2], f64[1], i64[1], i64[1], i64[1]", cache=True, inline="always", nogil=True)
def _collect_pos_sparse_fac(u_s, w_s, e_s, nz_u, nz_a, nz_b):
    """Collect nonzero unary and pair terms directly from ``(u_s, w_s, e_s)`` without building dense ``p_tmp``."""
    m = u_s.shape[0]
    nu = 0
    for i in range(m):
        if u_s[i, 0] > 0.0 or u_s[i, 1] > 0.0:
            if nu >= _SPARSE_POS_LIMIT:
                return -1, -1
            nz_u[nu] = i
            nu += 1
    np_cnt = 0
    e_any = e_s[0] > 0.0 or e_s[1] > 0.0 or e_s[2] > 0.0
    if e_any:
        for i in range(m):
            for j in range(i + 1, m):
                if (w_s[i, j] + w_s[j, i]) > 0.0:
                    if np_cnt >= _SPARSE_POS_LIMIT:
                        return -1, -1
                    nz_a[np_cnt] = i
                    nz_b[np_cnt] = j
                    np_cnt += 1
    return nu, np_cnt


@kernel(overloads="f64, f64[2], f64[2], f64[1], i64[1], i64, i64[1], i64[1], i64, i64[1]", cache=True, inline="always", nogil=True)
def _eval_positive_sparse_fac(c0_s, u_s, w_s, e_s, nz_u, nu, nz_a, nz_b, np_cnt, b):
    """Exact sparse non-negative evaluation reading ``w_s`` and ``e_s`` directly (zero ``p_tmp`` fill)."""
    total = c0_s
    for t in range(nu):
        i = nz_u[t]
        total += u_s[i, b[i]]
    for t in range(np_cnt):
        i = nz_a[t]
        j = nz_b[t]
        total += (w_s[i, j] + w_s[j, i]) * e_s[b[i] + b[j]]
    return total


@kernel(overloads=f"f64[1], f64[2], f64[3], {_CORE}, i64[1], f64[1], f64[2], {_FAC}", cache=True, nogil=True)
def _local_fields_impl(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, b, base, field, weights, e_norm):
    """Unified exact local fields and optionally cancellation-guarded base[n] = Q_n(b)."""
    n, m = unaries.shape
    use_fac = p_pos.shape[0] == 0 and e_norm.shape[0] > 0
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
                w_s = weights[sample]
                e_s = e_norm[sample]
                val_pos = c0[sample]
                for i in range(m):
                    val_pos += u_pos[sample, i, b[i]]
                    bi = b[i]
                    for j in range(i + 1, m):
                        pm = w_s[i, j] + w_s[j, i]
                        if pm > 0.0:
                            val_pos += pm * e_s[bi + b[j]]
                value = val_pos
            else:
                value = _eval_positive(c0[sample], u_pos[sample], p_pos[sample], b)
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
    """Single- and pair-flip log-posterior gains plus saddle matrix in O(N m^2) (sparse-active + guarded fast path)."""
    n, m = field.shape
    for i in range(m):
        sign = 1.0 - 2.0 * b[i]
        single[i] = sign * prior[i]
        for j in range(i + 1, m):
            pair[i, j] = sign * prior[i] + (1.0 - 2.0 * b[j]) * prior[j]
            saddle[i, j] = 0.0
    log_single = np.empty(m)
    act_s = np.empty(m, np.int64)
    is_act = np.empty(m, np.bool_)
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
    for sample in range(n):
        if not use[sample]:
            continue
        # Only founders with nonzero field or nonzero coupling can change Q_sample(b) under 1- or 2-bit flips.
        n_act = 0
        for i in range(m):
            act = field[sample, i] != 0.0
            if not act:
                for j in range(m):
                    if j != i and couplings[sample, i, j] != 0.0:
                        act = True
                        break
            is_act[i] = act
            if act:
                act_s[n_act] = i
                n_act += 1
        if n_act == 0:
            continue
        reference = base[sample]
        log_ref = math.log(max(reference, _TINY))
        use_g = guarded and sample_guarded[sample]
        guard = POLYNOMIAL_CANCELLATION * scales[sample] if use_g else -1.0
        # 0 = unchecked, 1 = sparse (<= _SPARSE_POS_LIMIT nonzeros), 2 = dense probe, 3 = 6-region table built.
        pos_mode = 0
        have_p_tmp = False
        dense_hits = 0
        nu = 0
        np_cnt = 0
        for ai in range(n_act):
            i = act_s[ai]
            sign = 1.0 - 2.0 * b[i]
            raw_flipped = reference + sign * field[sample, i]
            if use_g and raw_flipped < guard:
                if pos_mode == 3:
                    flipped = q_single[i]
                else:
                    if pos_mode == 0:
                        if use_fac:
                            nu, np_cnt = _collect_pos_sparse_fac(
                                u_pos[sample], weights[sample], e_norm[sample], nz_u, nz_a, nz_b
                            )
                        else:
                            nu, np_cnt = _collect_pos_sparse(u_pos[sample], p_pos[sample], nz_u, nz_a, nz_b)
                        pos_mode = 1 if nu >= 0 else 2
                    if pos_mode == 1:
                        b[i] = 1 - b[i]
                        if use_fac:
                            flipped = _eval_positive_sparse_fac(
                                c0[sample], u_pos[sample], weights[sample], e_norm[sample], nz_u, nu, nz_a, nz_b, np_cnt, b
                            )
                        else:
                            flipped = _eval_positive_sparse(
                                c0[sample], u_pos[sample], p_pos[sample], nz_u, nu, nz_a, nz_b, np_cnt, b
                            )
                        b[i] = 1 - b[i]
                    else:
                        if use_fac and not have_p_tmp:
                            _fill_pos_pair_sample(weights[sample], e_norm[sample], m, p_tmp)
                            have_p_tmp = True
                        p_s = p_tmp if use_fac else p_pos[sample]
                        if dense_hits + 1 < _DENSE_TABLE_HITS:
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
        # Pairs with one active founder i and one inactive founder j have l11 == ls_i -> delta = ls_i - log_ref, saddle = 0!
        for ai in range(n_act):
            i = act_s[ai]
            di = log_single[i] - log_ref
            if di != 0.0:
                for j in range(i):
                    if not is_act[j]:
                        pair[j, i] += di
                for j in range(i + 1, m):
                    if not is_act[j]:
                        pair[i, j] += di
        # Pairs where BOTH founders are active.
        for ai in range(n_act):
            i = act_s[ai]
            sign = 1.0 - 2.0 * b[i]
            raw_flipped = reference + sign * field[sample, i]
            ls_i = log_single[i]
            for aj in range(ai + 1, n_act):
                j = act_s[aj]
                other = 1.0 - 2.0 * b[j]
                value = raw_flipped + other * field[sample, j] + sign * other * couplings[sample, i, j]
                if use_g and value < guard:
                    if pos_mode == 3:
                        value = q_pair[i, j]
                    else:
                        if pos_mode == 0:
                            if use_fac:
                                nu, np_cnt = _collect_pos_sparse_fac(
                                    u_pos[sample], weights[sample], e_norm[sample], nz_u, nz_a, nz_b
                                )
                            else:
                                nu, np_cnt = _collect_pos_sparse(u_pos[sample], p_pos[sample], nz_u, nz_a, nz_b)
                            pos_mode = 1 if nu >= 0 else 2
                        if pos_mode == 1:
                            b[i] = 1 - b[i]
                            b[j] = 1 - b[j]
                            if use_fac:
                                value = _eval_positive_sparse_fac(
                                    c0[sample], u_pos[sample], weights[sample], e_norm[sample], nz_u, nu, nz_a, nz_b, np_cnt, b
                                )
                            else:
                                value = _eval_positive_sparse(
                                    c0[sample], u_pos[sample], p_pos[sample], nz_u, nu, nz_a, nz_b, np_cnt, b
                                )
                            b[j] = 1 - b[j]
                            b[i] = 1 - b[i]
                        else:
                            if use_fac and not have_p_tmp:
                                _fill_pos_pair_sample(weights[sample], e_norm[sample], m, p_tmp)
                                have_p_tmp = True
                            p_s = p_tmp if use_fac else p_pos[sample]
                            if dense_hits + 1 < _DENSE_TABLE_HITS:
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


@kernel(overloads="i64[1], f64[1], f64[2], i64, f64", cache=True, nogil=True)
def _select_sub_core(core, single, pair, exact_bits, improvement):
    """Select up to ``exact_bits`` most-uncertain core positions via leader-anchored whole-class admission (D05-15b,c)."""
    c = len(core)
    u_score = np.empty(c, np.float64)
    for t in range(c):
        ci = core[t]
        sc = single[ci]
        for u_t in range(c):
            if u_t != t:
                cu = core[u_t]
                pv = pair[ci, cu] if ci < cu else pair[cu, ci]
                if pv > sc:
                    sc = pv
        u_score[t] = sc
    u_order = np.argsort(-u_score, kind="mergesort")
    sub_pos = np.empty(exact_bits, np.int64)
    n_sub = np.int64(0)
    pos_u = 0
    while pos_u < c:
        leader_v = u_score[u_order[pos_u]]
        cls_end = pos_u + 1
        while cls_end < c and (leader_v - u_score[u_order[cls_end]]) <= improvement:
            cls_end += 1
        cls_size = cls_end - pos_u
        if n_sub + cls_size > exact_bits:
            break
        for p_u in range(pos_u, cls_end):
            sub_pos[n_sub] = u_order[p_u]
            n_sub += 1
        pos_u = cls_end
    return sub_pos, n_sub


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
    n_centers_pre_s2a = n_centers
    s2a_masks = np.empty(max(1, c), np.int64)
    n_s2a = np.int64(0)
    n_eff_s2a = 0.0
    for t in range(c):
        cm = base_mask ^ (np.int64(1) << t)
        seen = False
        for k_i in range(n_centers_pre_s2a):
            if center_masks[k_i] == cm:
                seen = True
                break
        if not seen:
            s_val = single[core[t]]
            # Continuous effective single-bit tie mass (2 * sigmoid(single) = 1.0 at exact tie, decays smoothly).
            n_eff_s2a += 2.0 * _logistic(s_val)
            if s_val >= -improvement:
                s2a_masks[n_s2a] = cm
                n_s2a += 1
    if n_s2a > 0 and n_centers + n_s2a <= _MAX_BALL_CENTERS:
        for k_i in range(n_s2a):
            center_masks[n_centers] = s2a_masks[k_i]
            n_centers += 1
    slack_a = float(_MAX_BALL_CENTERS - n_centers_pre_s2a)
    if n_eff_s2a > slack_a:
        u_oa = (n_eff_s2a - slack_a) / 1.0
        ov_a = 1.0 if u_oa >= 1.0 else u_oa * u_oa * (3.0 - 2.0 * u_oa)
    else:
        ov_a = 0.0

    # 2b. Barrier-separated exact pair ties in core: admit whole class or none (smooth Boltzmann guard if radius < 2).
    n_centers_pre_s2b = n_centers
    s2b_masks = np.empty(_MAX_BALL_CENTERS, np.int64)
    n_s2b = np.int64(0)
    n_eff_s2b = 0.0
    pair_overflow = False
    bar_w = np.empty(c, np.float64)
    for t in range(c):
        neg_s = -single[core[t]]
        if neg_s <= 0.0:
            bar_w[t] = 0.0
        elif neg_s >= 1.0:
            bar_w[t] = 1.0
        else:
            bar_w[t] = neg_s * neg_s * (3.0 - 2.0 * neg_s)
    for t1 in range(c):
        i1 = core[t1]
        bw1 = bar_w[t1]
        for t2 in range(t1 + 1, c):
            i2 = core[t2]
            bw12 = bw1 * bar_w[t2]
            if bw12 > 0.0 or (single[i1] < -improvement and single[i2] < -improvement):
                p_val = pair[i1, i2]
                cm = base_mask ^ (np.int64(1) << t1) ^ (np.int64(1) << t2)
                seen = False
                for k_i in range(n_centers_pre_s2b):
                    if center_masks[k_i] == cm:
                        seen = True
                        break
                if not seen:
                    if bw12 > 0.0:
                        n_eff_s2b += bw12 * 2.0 * _logistic(p_val)
                    if single[i1] < -improvement and single[i2] < -improvement and p_val >= -improvement:
                        if n_centers + n_s2b < _MAX_BALL_CENTERS:
                            s2b_masks[n_s2b] = cm
                        else:
                            pair_overflow = True
                        n_s2b += 1
    if n_s2b > 0 and not pair_overflow:
        for k_i in range(n_s2b):
            center_masks[n_centers] = s2b_masks[k_i]
            n_centers += 1
    slack_b = float(_MAX_BALL_CENTERS - n_centers_pre_s2b)
    if radius < 2 and n_eff_s2b > slack_b:
        u_ob = (n_eff_s2b - slack_b) / 1.0
        ov_b = 1.0 if u_ob >= 1.0 else u_ob * u_ob * (3.0 - 2.0 * u_ob)
    else:
        ov_b = 0.0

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
    # When a strongly pinned core founder suppresses global ~b while cand_b[0] holds the
    # unpinned-core complement optimum inside B(~b, R), also pair with b ^ cand_b[0] so both
    # complementary halves receive identical full-radius balls (F3 / D05-14).
    all_bits = (np.int64(1) << c) - 1
    has_unpinned_comp = False
    unpinned_comp_mask = np.int64(0)
    if n_cands > 0 and cand_vals[0] >= value - mm_nats:
        diff_m0 = np.int64(0)
        outside0 = False
        d0 = 0
        for i in range(m):
            if active_bit[i] and cand_b[0, i] != b[i]:
                t = core_pos[i]
                if t < 0:
                    outside0 = True
                    break
                diff_m0 |= np.int64(1) << t
                d0 += 1
        if not outside0 and d0 >= c - radius and diff_m0 != all_bits and diff_m0 != 0:
            has_unpinned_comp = True
            unpinned_comp_mask = diff_m0
    n_orig_centers = n_centers
    paired_cap = 4 * n_orig_centers if has_unpinned_comp else 2 * n_orig_centers
    paired = np.empty(paired_cap, np.int64)
    paired[:n_orig_centers] = center_masks[:n_orig_centers]
    for i in range(n_orig_centers):
        n_centers = _append_unique_mask(paired, n_centers, all_bits ^ center_masks[i])
        if has_unpinned_comp:
            n_centers = _append_unique_mask(paired, n_centers, unpinned_comp_mask ^ center_masks[i])
    center_masks = paired

    # Adaptive top-exact_bits uncertain sub-cube union (D05-15b,c): keeps the <= exact_bits most-uncertain core
    # founders exactly enumerated across c = 10 -> 11 and ball_radius step-downs in O(N * K^2) time, using
    # leader-anchored whole-class admission for exact founder-permutation and 0/1-swap equivariance.
    exact_bits = int(settings[SETTING_EXACT_BITS])
    sub_pos, n_sub = _select_sub_core(core, single, pair, exact_bits, improvement)
    sub_count = (np.int64(1) << n_sub) if n_sub > radius else np.int64(0)
    extra_rows = (3 * sub_count) if has_unpinned_comp else (2 * sub_count)

    # Enumerate union U = union_k B(center_k, radius) U Cube(sub_core, b) U Cube(sub_core, ~b).
    count = len(sizes)
    flip_masks = np.zeros(count, np.int64)
    for cfg in range(1, count):
        fm = np.int64(0)
        for a in range(sizes[cfg]):
            fm |= np.int64(1) << np.int64(flips[cfg, a])
        flip_masks[cfg] = fm

    total_rows = n_centers * count + extra_rows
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

    if sub_count > 0:
        sub_core = np.empty(n_sub, np.int64)
        sub_mask_bits = np.int64(0)
        for s_i in range(n_sub):
            sp_t = sub_pos[s_i]
            sub_core[s_i] = core[sp_t]
            sub_mask_bits |= np.int64(1) << sp_t
        base_out = base_mask & (all_bits ^ sub_mask_bits)
        comp_out = (all_bits ^ base_mask) & (all_bits ^ sub_mask_bits)
        b_comp = b.copy()
        for t in range(c):
            b_comp[core[t]] = 1 - b[core[t]]
        sub_ll_fwd = _core_cube_impl(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded,
            b, sub_core, weights, e_norm,
        )
        sub_ll_cmp = _core_cube_impl(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded,
            b_comp, sub_core, weights, e_norm,
        )
        lp_out_fwd = 0.0
        lp_out_cmp = 0.0
        for t in range(c):
            bit_t = np.int64(1) << t
            if (sub_mask_bits & bit_t) == 0:
                if (base_out & bit_t) != 0:
                    lp_out_fwd += prior[core[t]]
                if (comp_out & bit_t) != 0:
                    lp_out_cmp += prior[core[t]]
        off_sub = n_centers * count
        for code in range(sub_count):
            mk_sub = np.int64(0)
            lp_in = 0.0
            for s_i in range(n_sub):
                if ((code >> s_i) & 1) != 0:
                    mk_sub |= np.int64(1) << sub_pos[s_i]
                    lp_in += prior[sub_core[s_i]]
            all_masks[off_sub + code] = base_out | mk_sub
            all_lw[off_sub + code] = sub_ll_fwd[code] + lp_out_fwd + lp_in
            all_dist[off_sub + code] = np.int8(0)
            all_masks[off_sub + sub_count + code] = comp_out | mk_sub
            all_lw[off_sub + sub_count + code] = sub_ll_cmp[code] + lp_out_cmp + lp_in
            all_dist[off_sub + sub_count + code] = np.int8(0)
        if has_unpinned_comp:
            ucomp_out = (unpinned_comp_mask ^ base_mask) & (all_bits ^ sub_mask_bits)
            b_ucomp = b.copy()
            for t in range(c):
                if (unpinned_comp_mask & (np.int64(1) << t)) != 0:
                    b_ucomp[core[t]] = 1 - b[core[t]]
            sub_ll_ucmp = _core_cube_impl(
                constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded,
                b_ucomp, sub_core, weights, e_norm,
            )
            lp_out_ucmp = 0.0
            for t in range(c):
                bit_t = np.int64(1) << t
                if (sub_mask_bits & bit_t) == 0 and (ucomp_out & bit_t) != 0:
                    lp_out_ucmp += prior[core[t]]
            off_uc = off_sub + 2 * sub_count
            for code in range(sub_count):
                mk_sub = np.int64(0)
                lp_in = 0.0
                for s_i in range(n_sub):
                    if ((code >> s_i) & 1) != 0:
                        mk_sub |= np.int64(1) << sub_pos[s_i]
                        lp_in += prior[sub_core[s_i]]
                all_masks[off_uc + code] = ucomp_out | mk_sub
                all_lw[off_uc + code] = sub_ll_ucmp[code] + lp_out_ucmp + lp_in
                all_dist[off_uc + code] = np.int8(0)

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
    # Smooth Boltzmann omitted-tie shell floor (D05-15d): hits 0.5 at exact ties when overflowing
    # _MAX_BALL_CENTERS, decays smoothly with sigmoid(gain) and overflow weight instead of a binary cliff.
    if ov_a > 0.0:
        for t in range(c):
            ci = core[t]
            fl = ov_a * _logistic(single[ci])
            if fl > shell[ci]:
                shell[ci] = fl
            if fl > boundary:
                boundary = fl
    if ov_b > 0.0:
        for t1 in range(c):
            bw1 = bar_w[t1]
            if bw1 <= 0.0:
                continue
            i1 = core[t1]
            for t2 in range(t1 + 1, c):
                bw12 = bw1 * bar_w[t2]
                if bw12 > 0.0:
                    i2 = core[t2]
                    fl = ov_b * bw12 * _logistic(pair[i1, i2])
                    if fl > shell[i1]:
                        shell[i1] = fl
                    if fl > shell[i2]:
                        shell[i2] = fl
                    if fl > boundary:
                        boundary = fl
    return q, shell, boundary


@kernel(overloads=_fb("b[1], i64"), cache=True, nogil=True)
def _bounded_pair_marginals(gl, observed, weights, cohort, use, exact_bits):
    """Enclose marginals when a small amount of pair uncertainty connects otherwise small groups.

    A strict majority unordered pair is unique. Its likelihood is known for
    each assignment within its group. Bound *all* other mass by the minimum
    and maximum genotype likelihood. These bounds multiply across samples,
    so two independent sets of local tables bound every joint assignment.
    Decline if the lower bound does not account for a majority of the upper
    normaliser, or if the majority graph needs a larger cube.
    """
    k = weights.shape[1] - 1
    n = len(use)
    empty = np.empty(0)
    if exact_bits < 1:
        return empty, empty
    links = np.zeros((k, k))
    pairs = np.empty((n, 2), np.int64)
    main = np.zeros(n)
    tail = np.zeros(n)
    for s in range(n):
        if not use[s]:
            continue
        w = weights[s]
        a, b = 0, 0
        for i in range(k + 1):
            for j in range(i, k + 1):
                mass = w[i, j] if i == j else w[i, j] + w[j, i]
                if mass > main[s]:
                    tail[s] += main[s]
                    main[s] = mass
                    a, b = i, j
                else:
                    tail[s] += mass
        if main[s] <= tail[s]:
            return empty, empty
        pairs[s, 0], pairs[s, 1] = a, b
        if b < k:
            links[a, b] = 1.0

    group, sizes, groups = _interaction_components(links, np.ones(k, np.bool_), 0.0)
    width = sizes.max()
    if width > exact_bits:
        return empty, empty
    offsets = np.zeros(groups, np.int64)
    bit = np.empty(k, np.int64)
    for i in range(k):
        g = group[i]
        bit[i] = offsets[g]
        offsets[g] += 1
    lower = np.zeros((groups, 1 << width))
    upper = np.zeros_like(lower)
    for s in range(n):
        if not use[s]:
            continue
        a, b = pairs[s, 0], pairs[s, 1]
        g = group[a] if a < k else 0
        e = gl[s] / gl[s].sum()
        q0, q2 = cohort[s, 0], cohort[s, 1]
        q1 = max(0.0, 1.0 - q0 - q2)
        p = q2 + 0.5 * q1
        lo, hi = tail[s] * e.min(), tail[s] * e.max()
        for code in range(1 << sizes[g]):
            if a == k:
                v = q0 * e[0] + q1 * e[1] + q2 * e[2]
            else:
                i = (code >> bit[a]) & 1
                if b == k:
                    v = (1.0 - p) * e[i] + p * e[i + 1]
                else:
                    v = e[i + ((code >> bit[b]) & 1)]
            lower[g, code] += math.log(max(_TINY, main[s] * v + lo))
            upper[g, code] += math.log(max(_TINY, main[s] * v + hi))

    # For a founder in group g, all other groups contribute the same
    # log-normaliser ratio to the uncertainty in either allele's odds.
    gaps = np.empty(groups)
    gap = 0.0
    for g in range(groups):
        zl, zu = -np.inf, -np.inf
        for code in range(1 << sizes[g]):
            zl = _lse2(zl, lower[g, code])
            zu = _lse2(zu, upper[g, code])
        gaps[g] = max(0.0, zu - zl)
        gap += gaps[g]
    if gap >= math.log(2.0):
        return empty, empty
    mid, radius = np.empty(k), np.empty(k)
    for i in range(k):
        g = group[i]
        rlo, rhi, alo, ahi = -np.inf, -np.inf, -np.inf, -np.inf
        for code in range(1 << sizes[g]):
            if (code >> bit[i]) & 1:
                alo = _lse2(alo, lower[g, code])
                ahi = _lse2(ahi, upper[g, code])
            else:
                rlo = _lse2(rlo, lower[g, code])
                rhi = _lse2(rhi, upper[g, code])
        rest = gap - gaps[g]
        lo = math.exp(alo - _lse2(alo, rhi + rest))
        hi = math.exp(ahi + rest - _lse2(ahi + rest, rlo))
        mid[i] = 0.5 * (lo + hi)
        radius[i] = 0.5 * max(0.0, hi - lo)
    return mid, radius


@kernel(overloads=_fb("b[1], i64"), cache=True, nogil=True)
def _factor_marginals(gl, observed, weights, cohort, use, exact_bits):
    """Exact marginalisation when each sample has a small residual support.

    A mass shared by every ordered founder pair, or by every founder with
    background, depends only on the total number of ALT bits. Condition on
    that count. All other terms of *one sample* must remain together, since
    its likelihood sums over pairs before the log. No small entry is dropped.
    Return an empty vector if a component exceeds the ordinary cube limit.
    """
    k = weights.shape[1] - 1
    n = len(use)
    links = np.zeros((k, k))
    anchor = np.full(n, -1, np.int64)
    pair_floor = np.zeros(n)
    bg_floor = np.zeros(n)
    by_count = False
    if exact_bits < 1:
        return np.empty(0)
    for s in range(n):
        if not use[s]:
            continue
        w = weights[s]
        floor = w[0, 0]
        bg = w[0, k] + w[k, 0]
        for i in range(k):
            bg = min(bg, w[i, k] + w[k, i])
            for j in range(k):
                floor = min(floor, w[i, j])
        pair_floor[s] = floor
        bg_floor[s] = bg
        by_count = by_count or floor > 0.0 or bg > 0.0
        touched = 0
        for i in range(k):
            involved = w[i, k] + w[k, i] > bg
            if not involved:
                for j in range(k):
                    if w[i, j] > floor or w[j, i] > floor:
                        involved = True
                        break
            if involved:
                touched += 1
                if touched > exact_bits:
                    return np.empty(0)
                if anchor[s] < 0:
                    anchor[s] = i
                else:
                    links[anchor[s], i] = 1.0
    group, sizes, groups = _interaction_components(links, np.ones(k, np.bool_), 0.0)
    width = sizes.max()
    if width > exact_bits:
        return np.empty(0)

    # The local tables have at most 2**exact_bits entries. A sample with
    # no residual can go into any one table, including a background-only row.
    nodes = np.empty((groups, width), np.int64)
    for g in range(groups):
        nodes[g, :sizes[g]] = np.flatnonzero(group == g)
    limit = k if by_count else 0
    max_states = 1 << width
    population = np.zeros(max_states, np.int64)
    if by_count:
        for code in range(1, max_states):
            population[code] = population[code >> 1] + (code & 1)
    local = np.empty((groups, max_states))
    prefix = np.empty((groups + 1, limit + 1))
    after = np.empty(limit + 1)
    before = np.empty(limit + 1)
    log_alt = np.full(k, -np.inf)
    log_total = -np.inf
    e = np.empty(3)
    ur = np.empty((width, 2))
    pr = np.empty((width, width, 3))
    vals = np.empty(max_states)
    d0 = np.empty(max_states // 2)
    d1 = np.empty(max_states // 2)
    for total in range(limit + 1):
        local.fill(0.0)
        for s in range(n):
            if not use[s]:
                continue
            w = weights[s]
            e[:] = gl[s] / gl[s].sum()
            q0, q2 = cohort[s, 0], cohort[s, 1]
            q1 = max(0.0, 1.0 - q0 - q2)
            p = q2 + 0.5 * q1
            f0 = (1.0 - p) * e[0] + p * e[1]
            f1 = (1.0 - p) * e[1] + p * e[2]
            ref = k - total
            floor = pair_floor[s]
            constant = w[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2])
            constant += bg_floor[s] * (ref * f0 + total * f1)
            constant += floor * (ref * ref * e[0] + 2 * ref * total * e[1] + total * total * e[2])
            g = group[anchor[s]] if anchor[s] >= 0 else 0
            c = sizes[g]
            for a in range(c):
                i = nodes[g, a]
                bg = w[i, k] + w[k, i] - bg_floor[s]
                ur[a, 0] = bg * f0 + (w[i, i] - floor) * e[0]
                ur[a, 1] = bg * f1 + (w[i, i] - floor) * e[2]
                for d in range(a):
                    j = nodes[g, d]
                    mass = (w[i, j] - floor) + (w[j, i] - floor)
                    for z in range(3):
                        pr[d, a, z] = mass * e[z]
            _positive_quadratic_values(constant, ur[:c], pr, vals, d0, d1)
            for code in range(1 << c):
                local[g, code] += math.log(max(vals[code], _TINY))

        # Prefix and suffix count convolutions. Without a shared floor,
        # the single count slot sums all assignments independently.
        prefix.fill(-np.inf)
        prefix[0, 0] = 0.0
        for g in range(groups):
            for code in range(1 << sizes[g]):
                m = population[code]
                for prev in range(total + 1 - m):
                    prefix[g + 1, prev + m] = _lse2(prefix[g + 1, prev + m], prefix[g, prev] + local[g, code])
        log_total = _lse2(log_total, prefix[groups, total])
        after.fill(-np.inf)
        after[total] = 0.0
        for g in range(groups - 1, -1, -1):
            before.fill(-np.inf)
            for code in range(1 << sizes[g]):
                m = population[code]
                log_mass = -np.inf
                for prev in range(total + 1 - m):
                    suffix = local[g, code] + after[prev + m]
                    before[prev] = _lse2(before[prev], suffix)
                    log_mass = _lse2(log_mass, prefix[g, prev] + suffix)
                for a in range(sizes[g]):
                    if (code >> a) & 1:
                        i = nodes[g, a]
                        log_alt[i] = _lse2(log_alt[i], log_mass)
            before, after = after, before
    return np.minimum(1.0, np.exp(log_alt - log_total))


@kernel(overloads=_fb("b[1], f64[2], f64[3], f64[1], f64[1]"), cache=True, nogil=True)
def _factor_marginals_with_info(gl, observed, weights, cohort, use, unaries, couplings, carrier_mass, settings):
    """Exact factorized marginals plus exact support diagnostics (``info``) without running BP or ascent (F080)."""
    k = weights.shape[1] - 1
    n = len(use)
    exact_bits = int(settings[SETTING_EXACT_BITS])
    info = np.zeros(INFO_FIELDS, np.int64)
    if exact_bits < 1:
        return np.empty(0), info
    links = np.zeros((k, k))
    anchor = np.full(n, -1, np.int64)
    pair_floor = np.zeros(n)
    bg_floor = np.zeros(n)
    by_count = False
    for s in range(n):
        if not use[s]:
            continue
        w = weights[s]
        floor = w[0, 0]
        bg = w[0, k] + w[k, 0]
        for i in range(k):
            bg = min(bg, w[i, k] + w[k, i])
            for j in range(k):
                floor = min(floor, w[i, j])
        pair_floor[s] = floor
        bg_floor[s] = bg
        by_count = by_count or floor > 0.0 or bg > 0.0
        touched = 0
        for i in range(k):
            involved = w[i, k] + w[k, i] > bg
            if not involved:
                for j in range(k):
                    if w[i, j] > floor or w[j, i] > floor:
                        involved = True
                        break
            if involved:
                touched += 1
                if touched > exact_bits:
                    return np.empty(0), info
                if anchor[s] < 0:
                    anchor[s] = i
                else:
                    links[anchor[s], i] = 1.0
    group, sizes, groups = _interaction_components(links, np.ones(k, np.bool_), 0.0)
    width = sizes.max()
    if width > exact_bits:
        return np.empty(0), info

    nodes = np.empty((groups, width), np.int64)
    for g in range(groups):
        nodes[g, :sizes[g]] = np.flatnonzero(group == g)
    limit = k if by_count else 0
    max_states = 1 << width
    population = np.zeros(max_states, np.int64)
    if by_count:
        for code in range(1, max_states):
            population[code] = population[code >> 1] + (code & 1)
    local = np.empty((groups, max_states))
    g_off = np.empty(groups + 1, np.int64)
    g_off[0] = 0
    for g in range(groups):
        g_off[g + 1] = g_off[g] + (np.int64(1) << sizes[g])
    total_states = g_off[groups]
    local_all = np.empty((limit + 1, total_states), np.float64) if by_count else np.empty((0, 0), np.float64)
    mprefix = np.empty((groups + 1, limit + 1), np.float64) if by_count else np.empty((0, 0), np.float64)
    mchoice = np.empty((groups, limit + 1), np.int64) if by_count else np.empty((0, 0), np.int64)
    mode_peaks = np.full(limit + 1, -np.inf, np.float64) if by_count else np.empty(0, np.float64)
    mode_codes = np.zeros((limit + 1, groups), np.int64) if by_count else np.empty((0, 0), np.int64)
    prefix = np.empty((groups + 1, limit + 1))
    after = np.empty(limit + 1)
    before = np.empty(limit + 1)
    log_alt = np.full(k, -np.inf)
    log_total = -np.inf
    e = np.empty(3)
    ur = np.empty((width, 2))
    pr = np.empty((width, width, 3))
    vals = np.empty(max_states)
    d0 = np.empty(max_states // 2)
    d1 = np.empty(max_states // 2)
    for total in range(limit + 1):
        local.fill(0.0)
        for s in range(n):
            if not use[s]:
                continue
            w = weights[s]
            e[:] = gl[s] / gl[s].sum()
            q0, q2 = cohort[s, 0], cohort[s, 1]
            q1 = max(0.0, 1.0 - q0 - q2)
            p = q2 + 0.5 * q1
            f0 = (1.0 - p) * e[0] + p * e[1]
            f1 = (1.0 - p) * e[1] + p * e[2]
            ref = k - total
            floor = pair_floor[s]
            constant = w[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2])
            constant += bg_floor[s] * (ref * f0 + total * f1)
            constant += floor * (ref * ref * e[0] + 2 * ref * total * e[1] + total * total * e[2])
            g = group[anchor[s]] if anchor[s] >= 0 else 0
            c = sizes[g]
            for a in range(c):
                i = nodes[g, a]
                bg = w[i, k] + w[k, i] - bg_floor[s]
                ur[a, 0] = bg * f0 + (w[i, i] - floor) * e[0]
                ur[a, 1] = bg * f1 + (w[i, i] - floor) * e[2]
                for d in range(a):
                    j = nodes[g, d]
                    mass = (w[i, j] - floor) + (w[j, i] - floor)
                    for z in range(3):
                        pr[d, a, z] = mass * e[z]
            _positive_quadratic_values(constant, ur[:c], pr, vals, d0, d1)
            for code in range(1 << c):
                local[g, code] += math.log(max(vals[code], _TINY))

        if by_count:
            for g in range(groups):
                off_g = g_off[g]
                n_st = np.int64(1) << sizes[g]
                for code in range(n_st):
                    local_all[total, off_g + code] = local[g, code]
            mprefix.fill(-np.inf)
            mprefix[0, 0] = 0.0
        prefix.fill(-np.inf)
        prefix[0, 0] = 0.0
        for g in range(groups):
            for code in range(1 << sizes[g]):
                m = population[code]
                lv = local[g, code]
                for prev in range(total + 1 - m):
                    prefix[g + 1, prev + m] = _lse2(prefix[g + 1, prev + m], prefix[g, prev] + lv)
                    if by_count:
                        cand_m = mprefix[g, prev] + lv
                        if cand_m > mprefix[g + 1, prev + m]:
                            mprefix[g + 1, prev + m] = cand_m
                            mchoice[g, prev + m] = code
        log_total = _lse2(log_total, prefix[groups, total])
        if by_count:
            mode_peaks[total] = mprefix[groups, total]
            rem = np.int64(total)
            for g in range(groups - 1, -1, -1):
                c_g = mchoice[g, rem]
                mode_codes[total, g] = c_g
                rem -= population[c_g]
        after.fill(-np.inf)
        after[total] = 0.0
        for g in range(groups - 1, -1, -1):
            before.fill(-np.inf)
            for code in range(1 << sizes[g]):
                m = population[code]
                log_mass = -np.inf
                for prev in range(total + 1 - m):
                    suffix = local[g, code] + after[prev + m]
                    before[prev] = _lse2(before[prev], suffix)
                    log_mass = _lse2(log_mass, prefix[g, prev] + suffix)
                for a in range(sizes[g]):
                    if (code >> a) & 1:
                        i = nodes[g, a]
                        log_alt[i] = _lse2(log_alt[i], log_mass)
            before, after = after, before
    q_out = np.minimum(1.0, np.exp(log_alt - log_total))

    # Populate exact diagnostics directly from the factor tables without running BP/ascent.
    prior_z = np.zeros(k)
    active_bit, n_active = _active_bits(unaries, couplings, use, prior_z)
    cost = settings[SETTING_CERTAIN_NATS]
    improvement = settings[SETTING_IMPROVEMENT]
    mm_nats = settings[SETTING_MULTIMODAL_NATS]
    if not by_count:
        best_code = np.zeros(groups, np.int64)
        peak_g = np.empty(groups, np.float64)
        single = np.full(k, -np.inf, np.float64)
        uncertain = np.zeros(k, np.bool_)
        for g in range(groups):
            sz = sizes[g]
            n_st = np.int64(1) << sz
            bc = np.int64(0)
            pk = local[g, 0]
            for code in range(1, n_st):
                if local[g, code] > pk:
                    pk = local[g, code]
                    bc = code
            best_code[g] = bc
            peak_g[g] = pk
            for a in range(sz):
                ia = nodes[g, a]
                s_a = local[g, bc ^ (np.int64(1) << a)] - pk
                single[ia] = s_a
                if not (s_a < -cost):
                    uncertain[ia] = True
            for a in range(sz):
                ia = nodes[g, a]
                for b_i in range(a + 1, sz):
                    ib = nodes[g, b_i]
                    p_ab = local[g, bc ^ (np.int64(1) << a) ^ (np.int64(1) << b_i)] - pk
                    if not (p_ab < -cost):
                        uncertain[ia] = True
                        uncertain[ib] = True
        core_size = np.int64(0)
        in_core = np.zeros(k, np.bool_)
        for i in range(k):
            if uncertain[i] and active_bit[i]:
                in_core[i] = True
                core_size += 1
        info[INFO_CORE] = core_size
        if core_size <= exact_bits:
            info[INFO_METHOD] = METHOD_CORE_CUBE
            info[INFO_RADIUS] = 0
        else:
            info[INFO_METHOD] = METHOD_CORE_BALL
            info[INFO_RADIUS] = ball_radius(core_size, settings)
        # Complement mode & carried barrier-trapped multimodality (matches _detect_multimodal).
        comp_drop = 0.0
        comp_carried_bar = np.int64(0)
        comp_d_req = np.int64(0)
        comp_req_out = False
        for g in range(groups):
            sz = sizes[g]
            bc = best_code[g]
            cc = bc
            for a in range(sz):
                if active_bit[nodes[g, a]]:
                    cc ^= np.int64(1) << a
            cv = local[g, cc]
            comp_drop += cv - peak_g[g]
            for a in range(sz):
                ia = nodes[g, a]
                if active_bit[ia]:
                    bar_b = single[ia] < -improvement
                    bar_c = (local[g, cc ^ (np.int64(1) << a)] - cv) < -improvement
                    if bar_b and bar_c and carrier_mass[ia] >= _MIN_MULTIMODAL_MASS:
                        comp_carried_bar += 1
                    if bar_b or bar_c:
                        comp_d_req += 1
                        if not in_core[ia]:
                            comp_req_out = True
        if n_active > 0 and comp_drop >= -mm_nats:
            info[INFO_COMPLEMENT_MODE] = 1
            if comp_carried_bar > 0 and (
                comp_req_out or (info[INFO_METHOD] == METHOD_CORE_BALL and comp_d_req > info[INFO_RADIUS])
            ):
                info[INFO_MULTIMODAL] = 1
        if info[INFO_MULTIMODAL] == 0:
            # Check per-group alternate local optima (and combined zero-drop / small-drop alternates).
            comb_drop = 0.0
            comb_d_req = np.int64(0)
            comb_carried = np.int64(0)
            comb_out = False
            for g in range(groups):
                sz = sizes[g]
                n_st = np.int64(1) << sz
                bc = best_code[g]
                pk = peak_g[g]
                best_alt_drop = -np.inf
                best_alt_d = np.int64(0)
                best_alt_car = np.int64(0)
                best_alt_out = False
                for code in range(n_st):
                    if code == bc:
                        continue
                    v_c = local[g, code]
                    if v_c < pk - mm_nats:
                        continue
                    is_loc_opt = True
                    for a in range(sz):
                        if local[g, code ^ (np.int64(1) << a)] > v_c + improvement:
                            is_loc_opt = False
                            break
                    if not is_loc_opt:
                        continue
                    n_cb = np.int64(0)
                    d_r = np.int64(0)
                    r_out = False
                    for a in range(sz):
                        ia = nodes[g, a]
                        if active_bit[ia] and (((code ^ bc) >> a) & 1) != 0:
                            bar_b = single[ia] < -improvement
                            bar_c = (local[g, code ^ (np.int64(1) << a)] - v_c) < -improvement
                            if bar_b and bar_c and carrier_mass[ia] >= _MIN_MULTIMODAL_MASS:
                                n_cb += 1
                            if bar_b or bar_c:
                                d_r += 1
                                if not in_core[ia]:
                                    r_out = True
                    if n_cb > 0 and (r_out or (info[INFO_METHOD] == METHOD_CORE_BALL and d_r > info[INFO_RADIUS])):
                        info[INFO_MULTIMODAL] = 1
                        break
                    if n_cb > 0 and (v_c - pk) > best_alt_drop:
                        best_alt_drop = v_c - pk
                        best_alt_d = d_r
                        best_alt_car = n_cb
                        best_alt_out = r_out
                if info[INFO_MULTIMODAL] != 0:
                    break
                if best_alt_car > 0 and comb_drop + best_alt_drop >= -mm_nats:
                    comb_drop += best_alt_drop
                    comb_d_req += best_alt_d
                    comb_carried += best_alt_car
                    comb_out = comb_out or best_alt_out
            if comb_carried > 0 and (
                comb_out or (info[INFO_METHOD] == METHOD_CORE_BALL and comb_d_req > info[INFO_RADIUS])
            ):
                info[INFO_MULTIMODAL] = 1
    else:
        best_total = np.int64(0)
        best_peak = mode_peaks[0]
        for t in range(1, limit + 1):
            if mode_peaks[t] > best_peak:
                best_peak = mode_peaks[t]
                best_total = np.int64(t)
        best_code = mode_codes[best_total]
        base_at = np.zeros(limit + 1, np.float64)
        for t in range(limit + 1):
            acc_t = 0.0
            for g in range(groups):
                acc_t += local_all[t, g_off[g] + best_code[g]]
            base_at[t] = acc_t
        single = np.full(k, -np.inf, np.float64)
        uncertain = np.zeros(k, np.bool_)
        bit_of = np.empty(k, np.int64)
        grp_of = np.empty(k, np.int64)
        pos_of = np.empty(k, np.int64)
        for g in range(groups):
            sz = sizes[g]
            bc = best_code[g]
            off_g = g_off[g]
            for a in range(sz):
                ia = nodes[g, a]
                ba = (bc >> a) & 1
                bit_of[ia] = ba
                grp_of[ia] = g
                pos_of[ia] = a
                t1 = best_total - 1 if ba else best_total + 1
                s_a = (
                    base_at[t1]
                    - local_all[t1, off_g + bc]
                    + local_all[t1, off_g + (bc ^ (np.int64(1) << a))]
                    - best_peak
                )
                single[ia] = s_a
                if not (s_a < -cost):
                    uncertain[ia] = True
        for ia in range(k):
            g1 = grp_of[ia]
            a1 = pos_of[ia]
            b1 = bit_of[ia]
            bc1 = best_code[g1]
            off1 = g_off[g1]
            for ib in range(ia + 1, k):
                g2 = grp_of[ib]
                a2 = pos_of[ib]
                b2 = bit_of[ib]
                t2 = best_total + (1 - 2 * b1) + (1 - 2 * b2)
                if g1 == g2:
                    p_ab = (
                        base_at[t2]
                        - local_all[t2, off1 + bc1]
                        + local_all[t2, off1 + (bc1 ^ (np.int64(1) << a1) ^ (np.int64(1) << a2))]
                        - best_peak
                    )
                else:
                    bc2 = best_code[g2]
                    off2 = g_off[g2]
                    p_ab = (
                        base_at[t2]
                        - local_all[t2, off1 + bc1]
                        + local_all[t2, off1 + (bc1 ^ (np.int64(1) << a1))]
                        - local_all[t2, off2 + bc2]
                        + local_all[t2, off2 + (bc2 ^ (np.int64(1) << a2))]
                        - best_peak
                    )
                if not (p_ab < -cost):
                    uncertain[ia] = True
                    uncertain[ib] = True
        core_size = np.int64(0)
        in_core = np.zeros(k, np.bool_)
        for i in range(k):
            if uncertain[i] and active_bit[i]:
                in_core[i] = True
                core_size += 1
        info[INFO_CORE] = core_size
        if core_size <= exact_bits:
            info[INFO_METHOD] = METHOD_CORE_CUBE
            info[INFO_RADIUS] = 0
        else:
            info[INFO_METHOD] = METHOD_CORE_BALL
            info[INFO_RADIUS] = ball_radius(core_size, settings)
        # Complement mode & carried barrier-trapped multimodality (matches _detect_multimodal).
        comp_code = np.empty(groups, np.int64)
        comp_total = np.int64(0)
        for g in range(groups):
            sz = sizes[g]
            cc = best_code[g]
            for a in range(sz):
                if active_bit[nodes[g, a]]:
                    cc ^= np.int64(1) << a
            comp_code[g] = cc
            comp_total += population[cc]
        comp_val = 0.0
        comp_bm1 = 0.0
        comp_bp1 = 0.0
        for g in range(groups):
            idx_c = g_off[g] + comp_code[g]
            comp_val += local_all[comp_total, idx_c]
            if comp_total > 0:
                comp_bm1 += local_all[comp_total - 1, idx_c]
            if comp_total < k:
                comp_bp1 += local_all[comp_total + 1, idx_c]
        comp_drop = comp_val - best_peak
        if n_active > 0 and comp_drop >= -mm_nats:
            info[INFO_COMPLEMENT_MODE] = 1
            comp_carried_bar = np.int64(0)
            comp_d_req = np.int64(0)
            comp_req_out = False
            for g in range(groups):
                sz = sizes[g]
                cc = comp_code[g]
                off_g = g_off[g]
                for a in range(sz):
                    ia = nodes[g, a]
                    if active_bit[ia]:
                        bc_a = (cc >> a) & 1
                        tc1 = comp_total - 1 if bc_a else comp_total + 1
                        base_tc = comp_bm1 if bc_a else comp_bp1
                        s_c = (
                            base_tc
                            - local_all[tc1, off_g + cc]
                            + local_all[tc1, off_g + (cc ^ (np.int64(1) << a))]
                            - comp_val
                        )
                        bar_b = single[ia] < -improvement
                        bar_c = s_c < -improvement
                        if bar_b and bar_c and carrier_mass[ia] >= _MIN_MULTIMODAL_MASS:
                            comp_carried_bar += 1
                        if bar_b or bar_c:
                            comp_d_req += 1
                            if not in_core[ia]:
                                comp_req_out = True
            if comp_carried_bar > 0 and (
                comp_req_out or (info[INFO_METHOD] == METHOD_CORE_BALL and comp_d_req > info[INFO_RADIUS])
            ):
                info[INFO_MULTIMODAL] = 1
        if info[INFO_MULTIMODAL] == 0:
            for t in range(limit + 1):
                if t == best_total or mode_peaks[t] < best_peak - mm_nats:
                    continue
                v_t = mode_peaks[t]
                t_bm1 = 0.0
                t_bp1 = 0.0
                for g in range(groups):
                    idx_t = g_off[g] + mode_codes[t, g]
                    if t > 0:
                        t_bm1 += local_all[t - 1, idx_t]
                    if t < k:
                        t_bp1 += local_all[t + 1, idx_t]
                is_loc_opt = True
                n_cb = np.int64(0)
                d_r = np.int64(0)
                r_out = False
                for g in range(groups):
                    sz = sizes[g]
                    mc = mode_codes[t, g]
                    bc = best_code[g]
                    off_g = g_off[g]
                    for a in range(sz):
                        ia = nodes[g, a]
                        ba = (mc >> a) & 1
                        t1 = t - 1 if ba else t + 1
                        base_t1 = t_bm1 if ba else t_bp1
                        s_c = (
                            base_t1
                            - local_all[t1, off_g + mc]
                            + local_all[t1, off_g + (mc ^ (np.int64(1) << a))]
                            - v_t
                        )
                        if s_c > improvement:
                            is_loc_opt = False
                            break
                        if active_bit[ia] and (((mc ^ bc) >> a) & 1) != 0:
                            bar_b = single[ia] < -improvement
                            bar_c = s_c < -improvement
                            if bar_b and bar_c and carrier_mass[ia] >= _MIN_MULTIMODAL_MASS:
                                n_cb += 1
                            if bar_b or bar_c:
                                d_r += 1
                                if not in_core[ia]:
                                    r_out = True
                    if not is_loc_opt:
                        break
                if is_loc_opt and n_cb > 0 and (
                    r_out or (info[INFO_METHOD] == METHOD_CORE_BALL and d_r > info[INFO_RADIUS])
                ):
                    info[INFO_MULTIMODAL] = 1
                    break
        if info[INFO_MULTIMODAL] == 0:
            comb_drop = 0.0
            comb_d_req = np.int64(0)
            comb_carried = np.int64(0)
            comb_out = False
            for g in range(groups):
                sz = sizes[g]
                n_st = np.int64(1) << sz
                bc = best_code[g]
                pop_bc = population[bc]
                off_g = g_off[g]
                best_alt_drop = -np.inf
                best_alt_d = np.int64(0)
                best_alt_car = np.int64(0)
                best_alt_out = False
                for code in range(n_st):
                    if code == bc:
                        continue
                    t_c = best_total - pop_bc + population[code]
                    v_c = base_at[t_c] - local_all[t_c, off_g + bc] + local_all[t_c, off_g + code]
                    if v_c < best_peak - mm_nats:
                        continue
                    is_loc_opt = True
                    for a in range(sz):
                        ba = (code >> a) & 1
                        t1 = t_c - 1 if ba else t_c + 1
                        v_nbr = (
                            base_at[t1]
                            - local_all[t1, off_g + bc]
                            + local_all[t1, off_g + (code ^ (np.int64(1) << a))]
                        )
                        if v_nbr > v_c + improvement:
                            is_loc_opt = False
                            break
                    if not is_loc_opt:
                        continue
                    n_cb = np.int64(0)
                    d_r = np.int64(0)
                    r_out = False
                    for a in range(sz):
                        ia = nodes[g, a]
                        if active_bit[ia] and (((code ^ bc) >> a) & 1) != 0:
                            ba = (code >> a) & 1
                            t1 = t_c - 1 if ba else t_c + 1
                            v_nbr = (
                                base_at[t1]
                                - local_all[t1, off_g + bc]
                                + local_all[t1, off_g + (code ^ (np.int64(1) << a))]
                            )
                            bar_b = single[ia] < -improvement
                            bar_c = (v_nbr - v_c) < -improvement
                            if bar_b and bar_c and carrier_mass[ia] >= _MIN_MULTIMODAL_MASS:
                                n_cb += 1
                            if bar_b or bar_c:
                                d_r += 1
                                if not in_core[ia]:
                                    r_out = True
                    if n_cb > 0 and (r_out or (info[INFO_METHOD] == METHOD_CORE_BALL and d_r > info[INFO_RADIUS])):
                        info[INFO_MULTIMODAL] = 1
                        break
                    if population[code] == pop_bc and n_cb > 0 and (v_c - best_peak) > best_alt_drop:
                        best_alt_drop = v_c - best_peak
                        best_alt_d = d_r
                        best_alt_car = n_cb
                        best_alt_out = r_out
                if info[INFO_MULTIMODAL] != 0:
                    break
                if best_alt_car > 0 and comb_drop + best_alt_drop >= -mm_nats:
                    comb_drop += best_alt_drop
                    comb_d_req += best_alt_d
                    comb_carried += best_alt_car
                    comb_out = comb_out or best_alt_out
            if comb_carried > 0 and (
                comb_out or (info[INFO_METHOD] == METHOD_CORE_BALL and comb_d_req > info[INFO_RADIUS])
            ):
                info[INFO_MULTIMODAL] = 1
    return q_out, info


@kernel(
    overloads=f"f64[1], f64[2], f64[3], {_CORE}, {_FAC}, i64[1], i64[1], i8[2], f64[1], b[1], f64, i64[2], f64[1], i64",
    cache=True, nogil=True,
)
def _cube_union_marginals(
    constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, weights, e_norm,
    b, core, rows, log_likelihood, active, peak, candidates, scores, n_candidates,
):
    """Combine disjoint exact core cubes under the uniform site-release prior.

    Only the fixed active bits identify a cube. Multiple ascent endpoints can
    lead to the same cube, even from opposite sides of its internal modes.
    Each retained assignment contributes once, with its own likelihood.
    """
    k = len(b)
    outside = active.copy()
    for i in core:
        outside[i] = False
    seen = np.empty((2 * n_candidates + 2, k), np.int64)
    seen[0] = b
    n_seen = 1
    q = np.zeros(k)
    flags = np.zeros(rows.shape, np.bool_)
    zero_prior = np.zeros(len(rows))
    # Reuse the mode's likelihoods. Include the active-bit complements of
    # competing starts and, when there is competition, of the mode itself.
    log_total = -np.inf
    for idx in range(-1, 2 * n_candidates + 1):
        if idx == -1:
            centre = b
            ll = log_likelihood
        else:
            if idx == 2 * n_candidates:
                if n_seen == 1:
                    break
                centre = b.copy()
            else:
                if scores[idx // 2] < peak - SITE_BASIN_DROP_NATS:
                    continue
                centre = candidates[idx // 2].copy()
            if idx == 2 * n_candidates or idx % 2:
                for i in range(k):
                    if outside[i]:
                        centre[i] = 1 - centre[i]
            duplicate = False
            for j in range(n_seen):
                same = True
                for i in range(k):
                    if outside[i] and centre[i] != seen[j, i]:
                        same = False
                        break
                if same:
                    duplicate = True
                    break
            if duplicate:
                continue
            seen[n_seen] = centre
            n_seen += 1
            ll = _core_cube_impl(
                constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded,
                centre, core, weights, e_norm,
            )
            # Screen complements on the best assignment in the whole cube.
            if ll.max() < peak - SITE_BASIN_DROP_NATS:
                continue
        local, _, _, _ = support_marginals(centre, core, rows, flags, ll, zero_prior)
        best = ll.max()
        log_z = best + math.log(np.exp(ll - best).sum())
        combined = _lse2(log_total, log_z)
        q += math.exp(log_z - combined) * (local - q)
        log_total = combined
    return q


@kernel(overloads="f64, f64[2], f64[2], f64[1], i64[1], i64[1], f64[1]", cache=True, nogil=True)
def _outside_component_mass(c0, u_pos, w, e, b, group, fixed):
    """Positive mass of terms incident to neither endpoint of each component.

    Group the terms at b by the components of their endpoints. Excluding
    group g removes its row and column. Prefix and suffix sums avoid both
    cancellation and a full scan per exclusion. Inactive bits use the last bin.
    """
    groups = len(fixed)
    table = np.zeros((groups + 1, groups + 1))
    for i in range(len(b)):
        gi = group[i] if group[i] >= 0 else groups
        table[gi, gi] += u_pos[i, b[i]]
        for j in range(i + 1, len(b)):
            gj = group[j] if group[j] >= 0 else groups
            table[gi, gj] += (w[i, j] + w[j, i]) * e[b[i] + b[j]]
    fixed[:] = c0
    for i in range(groups + 1):
        prefix = 0.0
        for g in range(groups):
            if g != i:
                fixed[g] += prefix
            prefix += table[i, g]
        suffix = table[i, groups]
        for g in range(groups - 1, -1, -1):
            if g != i:
                fixed[g] += suffix
            suffix += table[i, g]


@kernel(
    overloads="f64[1], f64[2], f64[3], b[1], i64[1], i64[1], i64[1], f64[1], f64[3], f64[3], f64[2], f64[1], b[1], f64[2]",
    cache=True, nogil=True,
)
def _component_cube(base, field, couplings, use, b, core, group, c0, u_pos, weights, e_norm, scales, guarded, fixed):
    """Exact small-component log likelihoods from Q(b) and its local fields.

    Eliminate only the component's own terms from each field to recover the
    unary with the outside fixed. The constant then follows by evaluating the
    reduced polynomial at b. Component sizes are bounded by the exact-bit limit.
    """
    c = len(core)
    g = group[core[0]]
    size = 1 << c
    ll = np.zeros(size)
    unary = np.empty(c)
    coupling = np.zeros((c, c))
    u_r = np.empty((c, 2))
    p_r = np.empty((c, c, 3))
    d0 = np.empty(size // 2)
    d1 = np.empty(size // 2)
    for s in range(len(use)):
        if not use[s]:
            continue
        constant = base[s]
        for a in range(c):
            i = core[a]
            term = field[s, i]
            for d in range(c):
                if a != d and b[core[d]]:
                    term -= couplings[s, i, core[d]]
            unary[a] = term
            if b[i]:
                constant -= term
            for d in range(a):
                j = core[d]
                coupling[a, d] = couplings[s, i, j]
                if b[i] and b[j]:
                    constant -= coupling[a, d]
        values = quadratic_values(constant, unary, coupling)
        if guarded[s] and values.min() < POLYNOMIAL_CANCELLATION * scales[s]:
            # Build the non-incident terms once per guarded sample and basin.
            # Across disjoint components each bit visits all its neighbours once.
            w = weights[s]
            e = e_norm[s]
            if fixed[s, g] < 0.0:
                _outside_component_mass(c0[s], u_pos[s], w, e, b, group, fixed[s])
            for a in range(c):
                i = core[a]
                u_r[a, 0] = u_pos[s, i, 0]
                u_r[a, 1] = u_pos[s, i, 1]
                for j in range(len(b)):
                    if group[j] != g:
                        wij = w[i, j] + w[j, i]
                        u_r[a, 0] += wij * e[b[j]]
                        u_r[a, 1] += wij * e[b[j] + 1]
                for d in range(a):
                    j = core[d]
                    for dosage in range(3):
                        p_r[d, a, dosage] = (w[i, j] + w[j, i]) * e[dosage]
            _positive_quadratic_values(fixed[s, g], u_r, p_r, values, d0, d1)
        for code in range(size):
            ll[code] += math.log(max(values[code], _TINY))
    return ll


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
    # Try exact factorization FIRST (O(sum 2^|g|) + exact diagnostics, zero BP/ascent) before support search (F080).
    independent, info_fac = _factor_marginals_with_info(
        gl, observed, weights, cohort, use, unaries, couplings, mass, settings
    )
    if len(independent):
        return independent, count, mass, np.zeros(k), info_fac, 0.0, inside
    prior = np.zeros(k)
    if any_guarded:
        c0, u_pos, e_norm, scales = _feedback_positive_terms_factorized(gl, observed, weights, cohort, sample_guarded)
        p_pos = np.empty((0, 0, 0, 0))
    else:
        c0, u_pos, p_pos, scales = _empty_guard()
        e_norm = np.empty((0, 0))
    (
        b, core, rows, flips, sizes, log_likelihood, log_prior, _, _, info, active_bit, _multimodal_bits,
        single, pair, value, cand_b, cand_vals, n_cands,
    ) = _compact_core_support_full(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(any_guarded),
        prior, mass, settings, np.bool_(True), weights, e_norm,
    )
    bounded, radius = _bounded_pair_marginals(gl, observed, weights, cohort, use, int(settings[SETTING_EXACT_BITS]))
    if len(bounded):
        return bounded, count, mass, radius, info, radius.max(), inside
    if info[INFO_METHOD] == METHOD_CORE_BALL:
        q, shell, boundary = _symmetric_ball_marginals(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(any_guarded),
            prior, b, core, active_bit, flips, sizes, info[INFO_RADIUS], log_likelihood, log_prior,
            single, pair, value, cand_b, cand_vals, n_cands, settings, weights, e_norm,
        )
    else:
        q = _cube_union_marginals(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(any_guarded),
            weights, e_norm, b, core, rows, log_likelihood, active_bit, value, cand_b, cand_vals, n_cands,
        )
        shell = np.zeros(k)
        boundary = 0.0

    # Only the sparse ball needs local approximations for uncovered optima.
    if info[INFO_METHOD] == METHOD_CORE_BALL and n_cands > 0:
        in_core = np.zeros(k, np.bool_)
        c_len = len(core)
        for t in range(c_len):
            in_core[core[t]] = True
        n_active = 0
        for i in range(k):
            if active_bit[i]:
                n_active += 1
        radius = int(info[INFO_RADIUS])
        multi_ball_active = c_len <= 60 and radius > 0
        in_sub = np.zeros(k, np.bool_)
        has_sub = False
        has_ucomp_sub = False
        if multi_ball_active:
            sub_pos, n_sub = _select_sub_core(core, single, pair, int(settings[SETTING_EXACT_BITS]), settings[SETTING_IMPROVEMENT])
            if n_sub > radius:
                has_sub = True
                for s_i in range(n_sub):
                    in_sub[core[sub_pos[s_i]]] = True
                if cand_vals[0] >= value - settings[SETTING_MULTIMODAL_NATS]:
                    d0_u = 0
                    out0_u = False
                    for i in range(k):
                        if active_bit[i] and cand_b[0, i] != b[i]:
                            if in_core[i]:
                                d0_u += 1
                            else:
                                out0_u = True
                                break
                    if not out0_u and d0_u >= c_len - radius and d0_u < c_len and d0_u > 0:
                        has_ucomp_sub = True
        uniq_b = np.empty((2 * n_cands + 1, k), np.int64)
        uniq_val = np.empty(2 * n_cands + 1, np.float64)
        n_uniq = 0
        n_samp = len(use)
        base_u = np.zeros(n_samp, np.float64)
        field_u = np.zeros((n_samp, k), np.float64)
        comp_b = np.empty(k, np.int64)
        for idx in range(n_cands):
            val_c = cand_vals[idx]
            if val_c < value - SITE_BASIN_DROP_NATS:
                continue
            same_as_b = True
            outside = False
            d_core = 0
            diff_out_sub = 0
            same_out_sub = 0
            diff_out_ucomp = 0
            for i in range(k):
                if active_bit[i]:
                    differs = cand_b[idx, i] != b[i]
                    if differs:
                        same_as_b = False
                        if in_core[i]:
                            d_core += 1
                            if has_sub and not in_sub[i]:
                                diff_out_sub += 1
                        else:
                            outside = True
                    elif has_sub and in_core[i] and not in_sub[i]:
                        same_out_sub += 1
                    if has_ucomp_sub and in_core[i] and not in_sub[i] and cand_b[idx, i] != cand_b[0, i]:
                        diff_out_ucomp += 1
            if same_as_b:
                continue
            # Skip candidates already enumerated inside the core cube, symmetric ball union, or sub-cube.
            if not outside:
                if d_core <= radius:
                    continue
                if multi_ball_active and d_core >= c_len - radius:
                    continue
                if has_sub and (diff_out_sub == 0 or same_out_sub == 0 or (has_ucomp_sub and diff_out_ucomp == 0)):
                    continue
            # Deduplicate uncovered basins on active bits (keeping highest log-posterior).
            found_u = -1
            for u_i in range(n_uniq):
                same_u = True
                for i in range(k):
                    if active_bit[i] and cand_b[idx, i] != uniq_b[u_i, i]:
                        same_u = False
                        break
                if same_u:
                    found_u = u_i
                    break
            if found_u >= 0:
                if val_c > uniq_val[found_u]:
                    uniq_val[found_u] = val_c
            else:
                for i in range(k):
                    uniq_b[n_uniq, i] = cand_b[idx, i]
                uniq_val[n_uniq] = val_c
                n_uniq += 1
            # Pair every uncovered basin with its exact active-bit complement ~b_u (when uncovered) so
            # Boltzmann weighting preserves exact 0/1 REF/ALT swap equivariance on symmetric sites.
            comp_same_b = True
            comp_outside = False
            comp_d_core = 0
            comp_diff_out = 0
            comp_same_out = 0
            comp_diff_ucomp = 0
            for i in range(k):
                cv = (1 - cand_b[idx, i]) if active_bit[i] else cand_b[idx, i]
                comp_b[i] = cv
                if active_bit[i]:
                    differs = cv != b[i]
                    if differs:
                        comp_same_b = False
                        if in_core[i]:
                            comp_d_core += 1
                            if has_sub and not in_sub[i]:
                                comp_diff_out += 1
                        else:
                            comp_outside = True
                    elif has_sub and in_core[i] and not in_sub[i]:
                        comp_same_out += 1
                    if has_ucomp_sub and in_core[i] and not in_sub[i] and cv != cand_b[0, i]:
                        comp_diff_ucomp += 1
            comp_covered = comp_same_b
            if not comp_covered and not comp_outside:
                if comp_d_core <= radius:
                    comp_covered = True
                elif multi_ball_active and comp_d_core >= c_len - radius:
                    comp_covered = True
                elif has_sub and (comp_diff_out == 0 or comp_same_out == 0 or (has_ucomp_sub and comp_diff_ucomp == 0)):
                    comp_covered = True
            if not comp_covered:
                found_c = -1
                for u_i in range(n_uniq):
                    same_u = True
                    for i in range(k):
                        if active_bit[i] and comp_b[i] != uniq_b[u_i, i]:
                            same_u = False
                            break
                    if same_u:
                        found_c = u_i
                        break
                if found_c < 0:
                    _local_fields_impl(
                        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded,
                        np.bool_(any_guarded), comp_b, base_u, field_u, weights, e_norm,
                    )
                    val_comp = _log_posterior(base_u, use, prior, comp_b)
                    if val_comp >= value - SITE_BASIN_DROP_NATS:
                        for i in range(k):
                            uniq_b[n_uniq, i] = comp_b[i]
                        uniq_val[n_uniq] = val_comp
                        n_uniq += 1
        if n_uniq > 0:
            # Close the active-bit complement pair {b, ~b_active} symmetrically with {b_u, ~b_u} (m1):
            # - When multi_ball_active and all active bits are in core (c_len == n_active), U is closed under
            #   active-bit complement and covers both B(b, r) and B(~b_active, r) (strictly disjoint whenever
            #   n_uniq > 0, since an uncovered state implies c_len >= 2*r + 2). Weighting U by
            #   exp(V(b)) + exp(V(~b_active)) matches the {b_u, ~b_u} pair weight in uniq_b, fixing the 2x
            #   Boltzmann bias and restoring exact REF/ALT swap equivariance on tied multi-clique sites.
            # - Otherwise (c_len < n_active or single-ball mode), ~b_active is outside U: keep w_primary = exp(V(b))
            #   (preserving exact 50/50 symmetry on tied basins with outside-of-core flips) and append ~b_active to
            #   uniq_b if not already present and within 40 nats of value.
            for i in range(k):
                comp_b[i] = (1 - b[i]) if active_bit[i] else b[i]
            comp_b0_in_u = multi_ball_active and c_len == n_active
            add_comp_b_to_primary = False
            val_comp_b = -np.inf
            if comp_b0_in_u:
                _local_fields_impl(
                    constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded,
                    np.bool_(any_guarded), comp_b, base_u, field_u, weights, e_norm,
                )
                val_comp_b = _log_posterior(base_u, use, prior, comp_b)
                # When a pinned core founder suppresses global ~b while cand_b[0] holds the
                # unpinned complement optimum covered inside B(~b, radius), use the peak of the
                # complement-side macro-basin so primary keeps its true 2-basin weight (F3).
                if cand_vals[0] > val_comp_b:
                    d0_c = 0
                    out0_c = False
                    for i in range(k):
                        if active_bit[i] and cand_b[0, i] != b[i]:
                            if in_core[i]:
                                d0_c += 1
                            else:
                                out0_c = True
                                break
                    if not out0_c and d0_c >= c_len - radius:
                        val_comp_b = cand_vals[0]
                if val_comp_b >= value - SITE_BASIN_DROP_NATS:
                    add_comp_b_to_primary = True
            else:
                found_b0 = -1
                for u_i in range(n_uniq):
                    same_u = True
                    for i in range(k):
                        if active_bit[i] and comp_b[i] != uniq_b[u_i, i]:
                            same_u = False
                            break
                    if same_u:
                        found_b0 = u_i
                        break
                if found_b0 < 0:
                    _local_fields_impl(
                        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded,
                        np.bool_(any_guarded), comp_b, base_u, field_u, weights, e_norm,
                    )
                    val_comp_b = _log_posterior(base_u, use, prior, comp_b)
                    if val_comp_b >= value - SITE_BASIN_DROP_NATS:
                        for i in range(k):
                            uniq_b[n_uniq, i] = comp_b[i]
                        uniq_val[n_uniq] = val_comp_b
                        n_uniq += 1
            max_v = value
            if add_comp_b_to_primary and val_comp_b > max_v:
                max_v = val_comp_b
            for u_i in range(n_uniq):
                if uniq_val[u_i] > max_v:
                    max_v = uniq_val[u_i]
            w_primary = math.exp(value - max_v)
            if add_comp_b_to_primary:
                w_primary += math.exp(val_comp_b - max_v)
            z_tot = w_primary
            w_u = np.empty(n_uniq, np.float64)
            for u_i in range(n_uniq):
                wu = math.exp(uniq_val[u_i] - max_v)
                w_u[u_i] = wu
                z_tot += wu
            inv_zt = 1.0 / z_tot
            b_u = np.empty(k, np.int64)
            single_u = np.empty(k, np.float64)
            pair_u = np.zeros((k, k), np.float64)
            saddle_u = np.zeros((k, k), np.float64)
            q_num = np.zeros(k, np.float64)
            qu_local = np.empty(k, np.float64)
            comp_nodes = np.empty(k, np.int64)
            f_mass_u = np.empty(k, np.float64)
            exact_bits_u = int(settings[SETTING_EXACT_BITS])
            for i in range(k):
                if active_bit[i]:
                    q_num[i] = w_primary * q[i]
            for u_i in range(n_uniq):
                for i in range(k):
                    b_u[i] = uniq_b[u_i, i]
                _local_fields_impl(
                    constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(any_guarded),
                    b_u, base_u, field_u, weights, e_norm,
                )
                _flip_gains_impl(
                    couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(any_guarded),
                    prior, b_u, base_u, field_u, single_u, pair_u, saddle_u, weights, e_norm,
                )
                # Component-local marginal for uncovered basin b_u (F3 / D05-14):
                # - Partition active bits into interaction components (|J_ij| or saddle_u > 0.05 nats)
                #   so independent soft components never distort each other's local radius-2 ball.
                # - Size-1: exact 2-state marginal from single_u; size-2: exact 4-state marginal from
                #   single_u + pair_u; soft barrier-free components of size 3..exact_bits (e.g.
                #   frustrated odd cliques): exact 2^|C| cube; all other components: component-local
                #   radius-2 Boltzmann marginal over {b_u} U 1-flips U 2-flips in O(|C|^2).
                for i in range(k):
                    for j in range(i + 1, k):
                        interaction = abs(pair_u[i, j] - single_u[i] - single_u[j])
                        saddle_u[i, j] = max(saddle_u[i, j], interaction)
                group, group_sizes, n_groups = _interaction_components(saddle_u, active_bit, _COMPONENT_INTERACTION_NATS)
                fixed = np.full((n_samp, n_groups), -1.0) if any_guarded else np.empty((0, 0))
                for root in range(n_groups):
                    sz = group_sizes[root]
                    pos = 0
                    for i in range(k):
                        if group[i] == root:
                            comp_nodes[pos] = i
                            pos += 1
                    if sz == 1:
                        i0 = comp_nodes[0]
                        pf = _logistic(single_u[i0])
                        qu_local[i0] = (1.0 - pf) if b_u[i0] else pf
                    elif sz == 2:
                        i0 = comp_nodes[0]
                        i1 = comp_nodes[1]
                        lo_i, hi_i = (i0, i1) if i0 < i1 else (i1, i0)
                        s_lo = single_u[lo_i]
                        s_hi = single_u[hi_i]
                        p_lh = pair_u[lo_i, hi_i]
                        mx_c = 0.0
                        if s_lo > mx_c:
                            mx_c = s_lo
                        if s_hi > mx_c:
                            mx_c = s_hi
                        if p_lh > mx_c:
                            mx_c = p_lh
                        w00 = math.exp(-mx_c)
                        w10 = math.exp(s_lo - mx_c)
                        w01 = math.exp(s_hi - mx_c)
                        w11 = math.exp(p_lh - mx_c)
                        inv_zc = 1.0 / (w00 + w10 + w01 + w11)
                        pf_lo = (w10 + w11) * inv_zc
                        pf_hi = (w01 + w11) * inv_zc
                        qu_local[lo_i] = (1.0 - pf_lo) if b_u[lo_i] else pf_lo
                        qu_local[hi_i] = (1.0 - pf_hi) if b_u[hi_i] else pf_hi
                    else:
                        use_exact_comp = False
                        if sz <= exact_bits_u:
                            all_soft = True
                            for a in range(sz):
                                ia = comp_nodes[a]
                                best_g = single_u[ia]
                                for bb in range(sz):
                                    if bb == a:
                                        continue
                                    ib = comp_nodes[bb]
                                    pv = pair_u[ia, ib] if ia < ib else pair_u[ib, ia]
                                    if pv > best_g:
                                        best_g = pv
                                if best_g <= -_SOFT_COMPONENT_GAIN_NATS:
                                    all_soft = False
                                    break
                            use_exact_comp = all_soft
                        if use_exact_comp:
                            comp_arr = np.empty(sz, np.int64)
                            for a in range(sz):
                                comp_arr[a] = comp_nodes[a]
                            comp_ll = _component_cube(
                                base_u, field_u, couplings, use, b_u, comp_arr, group, c0, u_pos, weights, e_norm,
                                scales, sample_guarded, fixed,
                            )
                            n_states = np.int64(1) << sz
                            mx_c = -np.inf
                            for code in range(n_states):
                                lv = comp_ll[code]
                                for a in range(sz):
                                    if ((code >> a) & 1) != 0:
                                        lv += prior[comp_arr[a]]
                                comp_ll[code] = lv
                                if lv > mx_c:
                                    mx_c = lv
                            zc = 0.0
                            for a in range(sz):
                                f_mass_u[a] = 0.0
                            for code in range(n_states):
                                wc = math.exp(comp_ll[code] - mx_c)
                                zc += wc
                                for a in range(sz):
                                    if ((code >> a) & 1) != 0:
                                        f_mass_u[a] += wc
                            inv_zc = 1.0 / zc
                            for a in range(sz):
                                qu_local[comp_arr[a]] = f_mass_u[a] * inv_zc
                        else:
                            mx_c = 0.0
                            for a in range(sz):
                                ia = comp_nodes[a]
                                if single_u[ia] > mx_c:
                                    mx_c = single_u[ia]
                                for bb in range(a + 1, sz):
                                    ib = comp_nodes[bb]
                                    pv = pair_u[ia, ib] if ia < ib else pair_u[ib, ia]
                                    if pv > mx_c:
                                        mx_c = pv
                            zc = math.exp(-mx_c)
                            for a in range(sz):
                                f_mass_u[a] = 0.0
                            for a in range(sz):
                                ia = comp_nodes[a]
                                w1 = math.exp(single_u[ia] - mx_c)
                                zc += w1
                                f_mass_u[a] += w1
                            for a in range(sz):
                                ia = comp_nodes[a]
                                for bb in range(a + 1, sz):
                                    ib = comp_nodes[bb]
                                    pv = pair_u[ia, ib] if ia < ib else pair_u[ib, ia]
                                    w2 = math.exp(pv - mx_c)
                                    zc += w2
                                    f_mass_u[a] += w2
                                    f_mass_u[bb] += w2
                            inv_zc = 1.0 / zc
                            for a in range(sz):
                                ia = comp_nodes[a]
                                pf = f_mass_u[a] * inv_zc
                                qu_local[ia] = (1.0 - pf) if b_u[ia] else pf
                wu = w_u[u_i]
                for i in range(k):
                    if active_bit[i]:
                        q_num[i] += wu * qu_local[i]
            for i in range(k):
                if active_bit[i]:
                    q[i] = min(1.0, max(0.0, q_num[i] * inv_zt))
                    shell[i] = shell[i] * w_primary * inv_zt

    for i in range(k):
        if not active_bit[i]:
            q[i] = _logistic(prior[i])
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
