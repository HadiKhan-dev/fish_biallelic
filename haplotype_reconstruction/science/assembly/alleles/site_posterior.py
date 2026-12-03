"""Shared founder-allele posterior at one site, without 2**m enumeration.

At one site the m free founder alleles b in {0, 1}^m are shared by every
sample. Each informative sample n contributes a positive quadratic
Q_n(b) = c_n + sum_i u_ni b_i + sum_{i<j} v_nij b_i b_j (its pair weights times
its genotype evidence, built with ``polynomials.add_dosage_term``). With
linear log-prior coefficients a (log prior odds; zero for a uniform prior),

    p(b) proportional to exp(a . b) * prod_n Q_n(b).

m <= MAX_EXACT_BITS: every configuration is enumerated (each caller's exact
code; local selection's context refit uses ``site_release_marginals``). Above that,
the uncertain core:

1. mode: deterministic loopy belief propagation with one factor per sample (a
   factor-to-bit message uses the preserved signed pairwise expression in
   _loopy_bp), thresholded at 1/2; steepest ascent over single and
   pair flips until none improves the log posterior, from that start and from
   its full allele complement, keeping the better optimum;
2. multimodal sites abstain: when the two starts end in different optima that
   lie within the release log odds (``multimodal_nats``, ln 999) of each other, the posterior has at least two
   comparable basins that no single or pair flip connects (e.g. sites where
   most carriers look heterozygous, nearly invariant under complementing every
   allele), the local certainty argument does not hold, and callers release
   nothing at the site (INFO_MULTIMODAL);
3. a founder is certain when its single flip and its pair flip with every other
   founder each cost more than SITE_CERTAIN_NATS at the mode;
4. the remaining core is enumerated exactly with the certain founders at the
   mode when it has at most MAX_EXACT_BITS founders; otherwise over the Hamming
   ball around the core's mode (recentred until its centre is the ball maximum)
   of the largest radius with at most SITE_BALL_CONFIGURATIONS configurations,
   but at least SITE_BALL_MINIMUM_RADIUS;
5. certain founders take their mode allele, core founders their marginal over
   the enumerated support. In the ball, a release is withheld when the marginal
   lies within SITE_SHELL_GUARD x (weight of the outermost-shell configurations
   that flip the founder) of the release threshold (``guard_withholds``).

Exact marginals of this model are #P-hard in general: above MAX_EXACT_BITS the
result is exact over the enumerated support only. Per site the work is
O(N m^2) per BP iteration and per ascent step, O(N (m^2 + 2^10)) for a core cube
and O(N m^3) for a radius-3 ball (Hamming-ball sizes are O(c^r)); configuration
likelihoods come from per-sample local fields, O(N) per configuration of a
bounded number of flips. Context refit and completion retain sparse flip sets through
prior and marginal accumulation: O(c^3) support memory and bookkeeping for
radius 3, without a dense configuration-by-founder table. The ascent and the
recentring stop at reported backstops (SITE_ASCENT_BACKSTOP, SITE_RECENTRE_BACKSTOP).

The constants reach the kernels through their ``settings`` argument
(``settings()``, a float64 vector indexed by the SETTING_* positions): Numba's
on-disk cache does not notice a changed imported global, so a cached kernel
could otherwise keep a stale value.

Among ascent moves and ball recentrings, take the first in fixed order within
SITE_IMPROVEMENT of the best, so symmetry-equivalent moves use founder order.
A flip, ball recentring or complement-start optimum must raise the log posterior by more
than SITE_IMPROVEMENT; this separates improvement from rounding-scale motion at zero gain.
In the context refit's carrier
support, a sample whose carrier probability is exactly 1/2 by symmetry (the refit's
founder prior is uniform) is not counted within SITE_HALF_BAND (the declared half-band policy)
of 1/2, and ``site_release_marginals`` returns the count and the mass
separately so that a mass sitting exactly at the support threshold (a sum of halves)
is decided by the caller's conservative band.

Owns the exact/core posterior kernels and named diagnostic indices (U09-U10).
Must not read environment, storage, clocks or execution policy.
Method: docs/methods/assembly.md#founder-allele-posteriors.
Long kernels remain whole to preserve their recurrence and arithmetic order.

"""

import math

import numpy as np
from numba import types

from haplotype_reconstruction.core.kernels import kernel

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
from .polynomials import add_dosage_term, pair_quadratic, quadratic_values, unknown_bit_index, weighted_terms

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
INFO_MULTIMODAL = 9  # the two starts' optima differ within multimodal_nats: no release
INFO_FIELDS = 10

_TINY = TINY_LIKELIHOOD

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


def settings(parameters: SitePosteriorParameters | None = None, *, reverse: bool = False) -> np.ndarray:
    """Build float64[14] kernel settings from explicit parameters and convention.

    Inputs are unchanged; the returned vector is newly allocated. No environment is read.
    """
    return (SitePosteriorParameters() if parameters is None else parameters).vector(reverse)


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "A", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _feedback_evidence(gl, e):
    """e = gl / sum(gl) (in place); False when the sample is uninformative (no likelihood mass, or flat evidence).
    ``gl`` are the caller's mixed likelihoods (the run's outlier rate against the cohort law,
    science.shared.observation): the outlier mixture is already in them."""
    total = gl.sum()
    if total <= 0:
        return False
    for genotype in range(3):
        e[genotype] = gl[genotype] / total
    return not np.max(e) - np.min(e) < FEEDBACK_UNIFORM_TOLERANCE


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "A", readonly=False),
            types.float64,
            types.float64,
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.float64,
            types.float64,
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _feedback_quadratic(e, w, q0, q2, fixed, bit_index, unary, coupling):
    """One sample's quadratic over the K founder alleles with a background state.

    w: float64[K + 1, K + 1] ordered-pair weights over K founders plus the background state (index K): a copy that
    no founder explains, under the unexplained copy's law (science.shared.misfit). (q0, q2) are the cell's cohort
    homozygote shares: one background copy draws its allele ALT with f = q2 + q1 / 2, two background copies draw
    the cohort genotype (q0, q1, q2). ``unary`` and ``coupling`` must be zero on entry; returns the constant.
    """
    k = len(unary)
    q1 = max(0.0, 1.0 - q0 - q2)
    q = q2 + 0.5 * q1
    constant = w[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2])
    for i in range(k):
        mass = w[i, k] + w[k, i]
        f0 = (1 - q) * e[0] + q * e[1]
        f1 = (1 - q) * e[1] + q * e[2]
        constant += mass * f0
        unary[i] += mass * (f1 - f0)
        for j in range(i, k):
            mass = w[i, j] if i == j else w[i, j] + w[j, i]
            constant = add_dosage_term(
                constant, unary, coupling, i, j, fixed, bit_index, mass * e[0], mass * e[1], mass * e[2]
            )
    return constant


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "A", readonly=False),
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
        ),
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _carrier_support(w, k, support, carried_mass, half_band):
    """Carrier support of each founder from one sample's pair weights (in place): the sample
    counts in ``support`` when it is more likely than not to carry the founder (by more than
    ``half_band``: an exact 1/2 by symmetry is not counted), and its carrier probability (a
    homozygote counts once) adds to ``carried_mass``. Returns the number of carrier decisions
    inside the band."""
    inside = 0
    for i in range(k):
        carried = w[i, :].sum() + w[:, i].sum() - w[i, i]
        carried_mass[i] += carried
        if carried > 0.5 + half_band:
            support[i] += 1.0
        elif carried >= 0.5 - half_band:
            inside += 1
    return inside


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.boolean, 1, "A", readonly=False),
            types.Array(types.float64, 3, "A", readonly=False),
            types.Array(types.float64, 2, "A", readonly=False),
            types.float64,
        ),
        (
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.boolean, 1, "A", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "A", readonly=False),
            types.float64,
        ),
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _exact_feedback(gl, observed, weights, cohort, half_band):
    """``site_release_marginals`` with the carrier count and mass separate and the number of
    carrier decisions inside the 1/2 band. ``cohort`` float64[N, 2]: the samples' cohort homozygote shares at the
    site, the background state's law (_feedback_quadratic)."""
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
        if not observed[sample]:
            continue
        if not _feedback_evidence(gl[sample], e):
            continue
        w = weights[sample]
        unary = np.zeros(k)
        coupling = np.zeros((k, k))
        q0 = cohort[sample, 0]
        q2 = cohort[sample, 1]
        constant = _feedback_quadratic(e, w, q0, q2, fixed, bit_index, unary, coupling)
        inside += _carrier_support(w, k, support, carried_mass, half_band)
        values = quadratic_values(constant, unary, coupling)
        scale = max(e[0], e[1], e[2])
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


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.boolean, 1, "A", readonly=False),
            types.Array(types.float64, 3, "A", readonly=False),
            types.Array(types.float64, 2, "A", readonly=False),
            types.float64,
        ),
        (
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.boolean, 1, "A", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "A", readonly=False),
            types.float64,
        ),
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _feedback_quadratics(gl, observed, weights, cohort, half_band):
    """Per-sample quadratics, carrier count and mass, and the carrier decisions inside the 1/2
    band, exactly as ``_exact_feedback`` builds them."""
    n, s, _ = weights.shape
    k = s - 1
    fixed = np.zeros(k, np.int8)
    bit_index = np.arange(k)
    constants = np.zeros(n)
    unaries = np.zeros((n, k))
    couplings = np.zeros((n, k, k))
    use = np.zeros(n, np.bool_)
    support = np.zeros(k)
    carried_mass = np.zeros(k)
    e = np.empty(3)
    inside = 0
    for sample in range(n):
        if not observed[sample]:
            continue
        if not _feedback_evidence(gl[sample], e):
            continue
        use[sample] = True
        w = weights[sample]
        constants[sample] = _feedback_quadratic(
            e, w, cohort[sample, 0], cohort[sample, 1], fixed, bit_index, unaries[sample], couplings[sample]
        )
        inside += _carrier_support(w, k, support, carried_mass, half_band)
    return constants, unaries, couplings, use, support, carried_mass, inside


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.int64, 2, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def completion_quadratics(
    evidence: np.ndarray,
    use: np.ndarray,
    weights: np.ndarray,
    pairs: np.ndarray,
    fixed: np.ndarray,
    unknown: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample quadratics in the unresolved alleles over unordered pair states.

    The construction of ``polynomials.shared_sample_likelihoods``: called
    founders enter through ``fixed``; only samples with ``use`` are built.
    """
    n = len(evidence)
    bits = len(unknown)
    bit_index = unknown_bit_index(len(fixed), unknown)
    constants = np.zeros(n)
    unaries = np.zeros((n, bits))
    couplings = np.zeros((n, bits, bits))
    terms = np.empty((len(pairs), 3))
    for sample in range(n):
        if not use[sample]:
            continue
        constants[sample] = pair_quadratic(
            weighted_terms(weights[sample], evidence[sample], terms),
            pairs,
            fixed,
            bit_index,
            unaries[sample],
            couplings[sample],
        )
    return constants, unaries, couplings


@kernel(overloads=((types.float64,),), cache=True, nogil=True)
def _logistic(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    value = math.exp(x)
    return value / (1.0 + value)


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _loopy_bp(constants, unaries, couplings, use, prior, settings):
    """Belief log-odds from damped flooding loopy BP, one factor per sample.

    Computes each message as log(E[Q_s(b) | b_i = 1] / E[Q_s(b) | b_i = 0]) under
    the product of cavity marginals. O(m^2) per sample.
    """
    n, m = unaries.shape
    damping = settings[SETTING_BP_DAMPING]
    tolerance = settings[SETTING_BP_TOLERANCE]
    message = np.zeros((n, m))
    total = prior.copy()
    belief = np.empty(m)
    field = np.empty(m)
    converged = False
    iterations = 0
    for iteration in range(int(settings[SETTING_BP_ITERATIONS])):
        iterations = iteration + 1
        largest = 0.0
        updated = prior.copy()
        for sample in range(n):
            if not use[sample]:
                continue
            for j in range(m):
                belief[j] = _logistic(total[j] - message[sample, j])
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
            for i in range(m):
                absent = constants[sample] + linear - unaries[sample, i] * belief[i] + (pairwise - belief[i] * field[i])
                present = absent + unaries[sample, i] + field[i]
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


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _local_fields(constants, unaries, couplings, use, b, base, field):
    """base[n] = Q_n(b) and field[n, i] = Q_n(b with b_i = 1) - Q_n(b with b_i = 0)."""
    n, m = unaries.shape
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
        base[sample] = value


@kernel(
    overloads=(
        (
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _flip_gains(couplings, use, prior, b, base, field, single, pair):
    """Log-posterior change of every single flip and pair flip (i < j) at b, O(N m^2).

    Flipping a set F changes Q_n by sum_{i in F} s_i h_i + sum_{i<j in F} s_i s_j v_ij,
    s_i = 1 - 2 b_i, from the local fields h at b.
    """
    n, m = field.shape
    for i in range(m):
        sign = 1.0 - 2.0 * b[i]
        single[i] = sign * prior[i]
        for j in range(i + 1, m):
            pair[i, j] = sign * prior[i] + (1.0 - 2.0 * b[j]) * prior[j]
    for sample in range(n):
        if not use[sample]:
            continue
        reference = base[sample]
        log_reference = math.log(max(reference, _TINY))
        for i in range(m):
            sign = 1.0 - 2.0 * b[i]
            flipped = reference + sign * field[sample, i]
            single[i] += math.log(max(flipped, _TINY)) - log_reference
            for j in range(i + 1, m):
                other = 1.0 - 2.0 * b[j]
                value = flipped + other * field[sample, j] + sign * other * couplings[sample, i, j]
                pair[i, j] += math.log(max(value, _TINY)) - log_reference


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _ascend(constants, unaries, couplings, use, prior, b, base, field, single, pair, settings):
    """Steepest single/pair-flip ascent of b in place; fields and gains end at b.

    A move must gain more than SITE_IMPROVEMENT, and among the moves the first (singles
    in founder order, then pairs in (i, j) order) within SITE_IMPROVEMENT of the largest gain is taken,
    so moves whose gains are equal by symmetry (exchangeable founders) are chosen by founder order,
    never by the last bits of their gains."""
    m = len(b)
    limit = int(settings[SETTING_ASCENT_BACKSTOP])
    improvement = settings[SETTING_IMPROVEMENT]
    steps = 0
    backstop = False
    while True:
        _local_fields(constants, unaries, couplings, use, b, base, field)
        _flip_gains(couplings, use, prior, b, base, field, single, pair)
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
            # Singles before pairs (fewest flips: a stated preference); inside each, founder order
            # is a convention (reversed under settings[SETTING_REVERSE]).
            reverse = settings[SETTING_REVERSE] > 0.5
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
                        if j > i and first < 0 and pair[i, j] >= cut:
                            first = i
                            second = j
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


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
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


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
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


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _ascended(constants, unaries, couplings, use, prior, start, settings):
    """Steepest single/pair-flip ascent from ``start``: optimum, base, fields, gains, log posterior."""
    n, m = unaries.shape
    b = start.copy()
    base = np.zeros(n)
    field = np.zeros((n, m))
    single = np.empty(m)
    pair = np.zeros((m, m))
    steps, backstop = _ascend(constants, unaries, couplings, use, prior, b, base, field, single, pair, settings)
    return b, base, field, single, pair, _log_posterior(base, use, prior, b), steps, backstop


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _core_cube(constants, unaries, couplings, use, b, core):
    """Log likelihood of every core assignment, the rest fixed at b (little-endian codes)."""
    n, m = unaries.shape
    c = len(core)
    count = 1 << c
    inside = np.zeros(m, np.bool_)
    for t in range(c):
        inside[core[t]] = True
    log_likelihood = np.zeros(count)
    unary = np.empty(c)
    coupling = np.zeros((c, c))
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
                value = couplings[sample, i, core[u]]
                coupling[t, u] = value
                coupling[u, t] = value
        values = quadratic_values(constant, unary, coupling)
        for code in range(count):
            log_likelihood[code] += math.log(max(values[code], _TINY))
    return log_likelihood


@kernel(
    overloads=(
        (
            types.int64,
            types.int64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _binomial(n, k):
    if k < 0 or k > n:
        return 0
    value = 1
    for t in range(1, k + 1):
        value = value * (n - k + t) // t
    return value


@kernel(
    overloads=(
        (
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def ball_radius(core_size: int, settings: np.ndarray) -> int:
    """Largest radius within SITE_BALL_CONFIGURATIONS, at least SITE_BALL_MINIMUM_RADIUS."""
    budget = int(settings[SETTING_BALL_CONFIGURATIONS])
    radius = 0
    size = 1
    while radius < core_size and size + _binomial(core_size, radius + 1) <= budget:
        radius += 1
        size += _binomial(core_size, radius)
    return max(radius, min(int(settings[SETTING_BALL_MINIMUM_RADIUS]), core_size))


@kernel(
    overloads=(
        (
            types.int64,
            types.int64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _ball_flips(core_size, radius):
    """Flip sets of the ball: the centre, then lexicographic subsets of size 1..radius."""
    count = 0
    for size in range(radius + 1):
        count += _binomial(core_size, size)
    width = max(radius, 1)
    # K <= 30: a flip index is -1 (padding) or 0..29, and a size is 0..30.
    # int8 is lossless; configuration counts and offsets remain machine-width integers.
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
    overloads=(
        (
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 2, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _ball_weights(couplings, use, prior, b, core, flips, sizes, base, field, log_likelihood, log_prior):
    """Log likelihood and log prior of every ball configuration relative to its centre b."""
    n = len(base)
    count = len(sizes)
    for config in range(count):
        log_likelihood[config] = 0.0
        value = 0.0
        for a in range(sizes[config]):
            i = core[flips[config, a]]
            value += (1.0 - 2.0 * b[i]) * prior[i]
        log_prior[config] = value
    for sample in range(n):
        if not use[sample]:
            continue
        reference = base[sample]
        log_reference = math.log(max(reference, _TINY))
        for config in range(1, count):
            value = reference
            for a in range(sizes[config]):
                i = core[flips[config, a]]
                sign = 1.0 - 2.0 * b[i]
                value += sign * field[sample, i]
                for d in range(a):
                    j = core[flips[config, d]]
                    value += sign * (1.0 - 2.0 * b[j]) * couplings[sample, i, j]
            log_likelihood[config] += math.log(max(value, _TINY)) - log_reference


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _core_ball(constants, unaries, couplings, use, prior, b, core, base, field, settings):
    """Recentred sparse Hamming ball; b, base and field end at its centre."""
    radius = ball_radius(len(core), settings)
    limit = int(settings[SETTING_RECENTRE_BACKSTOP])
    flips, sizes = _ball_flips(len(core), radius)
    count = len(sizes)
    log_likelihood = np.empty(count)
    log_prior = np.empty(count)
    recentres = 0
    backstop = False
    improvement = settings[SETTING_IMPROVEMENT]
    while True:
        _ball_weights(couplings, use, prior, b, core, flips, sizes, base, field, log_likelihood, log_prior)
        # Recentre on the first configuration (ball order) within SITE_IMPROVEMENT of the best one
        # when that beats the centre by more than SITE_IMPROVEMENT (the declared improvement band).
        largest = 0.0
        for config in range(1, count):
            value = log_likelihood[config] + log_prior[config]
            if value > largest:
                largest = value
        best = 0
        if largest > improvement:
            for config in range(1, count):
                if log_likelihood[config] + log_prior[config] >= largest - improvement:
                    best = config
                    break
            if settings[SETTING_REVERSE] > 0.5:
                # Fewest flips first (ball order by size: a stated preference); inside the size,
                # the subset order is a convention: the last qualifying subset under the reversal.
                for config in range(best + 1, count):
                    if sizes[config] != sizes[best]:
                        break
                    if log_likelihood[config] + log_prior[config] >= largest - improvement:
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
        _local_fields(constants, unaries, couplings, use, b, base, field)
    centre = 0.0
    for sample in range(len(base)):
        if use[sample]:
            centre += math.log(max(base[sample], _TINY))
    for config in range(count):
        log_likelihood[config] += centre
    log_prior = _ball_log_prior(b, core, flips, sizes, prior)
    return radius, flips, sizes, log_likelihood, log_prior, recentres, backstop


@kernel(
    overloads=(
        (
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 2, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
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


@kernel(
    overloads=(
        (
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _core_log_prior(rows, core, prior):
    """prior . b over the core bits of every support row (the rest is common to all rows)."""
    out = np.zeros(len(rows))
    for row in range(len(rows)):
        for t in range(len(core)):
            if rows[row, t]:
                out[row] += prior[core[t]]
    return out


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _compact_core_support(constants, unaries, couplings, use, prior, settings):
    """Uncertain-core support of p(b) ~ exp(prior . b) prod_n Q_n(b) for m > MAX_EXACT_BITS.

    The cube returns dense rows; the ball returns only sparse flips and sizes.
    The unused representation is empty. Both return absolute log likelihoods,
    core log priors and base/field at b. INFO_MULTIMODAL forbids a site release.
    """
    n, m = unaries.shape
    info: np.ndarray = np.zeros(INFO_FIELDS, np.int64)
    total, converged, _ = _loopy_bp(constants, unaries, couplings, use, prior, settings)
    if not converged:
        info[INFO_BP_NONCONVERGED] = 1
    start = np.zeros(m, np.int64)
    reverse = settings[SETTING_REVERSE] > 0.5
    for i in range(m):
        # An exactly zero BP marginal starts at REF: a default state (ALT under the reversal).
        if total[i] > 0.0 or (reverse and total[i] == 0.0):
            start[i] = 1
    # Two deterministic starts, the BP threshold and its allele complement:
    # single and pair flips cannot cross between complement basins.
    b, base, field, single, pair, value, steps, backstop = _ascended(
        constants, unaries, couplings, use, prior, start, settings
    )
    other, base_o, field_o, single_o, pair_o, value_o, steps_o, backstop_o = _ascended(
        constants, unaries, couplings, use, prior, 1 - start, settings
    )
    info[INFO_ASCENT_STEPS] = steps + steps_o
    if backstop or backstop_o:
        info[INFO_ASCENT_BACKSTOP] = 1
    if value_o > value + settings[SETTING_IMPROVEMENT]:
        # The complement start's optimum replaces the BP start's only when better by more than
        # the improvement quantum (equal optima by symmetry keep the BP start's).
        b, other = other, b
        base = base_o
        field = field_o
        single = single_o
        pair = pair_o
        value, value_o = value_o, value
        info[INFO_COMPLEMENT_MODE] = 1
    if value_o >= value - settings[SETTING_MULTIMODAL_NATS]:
        for i in range(m):
            if other[i] != b[i]:
                # Two comparable basins no single or pair flip connects.
                info[INFO_MULTIMODAL] = 1
                break
    uncertain = _locally_uncertain(single, pair, settings)
    c = 0
    for i in range(m):
        if uncertain[i]:
            c += 1
    core = np.empty(c, np.int64)
    position = 0
    for i in range(m):
        if uncertain[i]:
            core[position] = i
            position += 1
    info[INFO_CORE] = c
    rows = np.empty((0, 0), np.int8)
    flips = np.empty((0, 0), np.int8)
    sizes = np.empty(0, np.int8)
    if c <= settings[SETTING_EXACT_BITS]:
        info[INFO_METHOD] = METHOD_CORE_CUBE
        log_likelihood = _core_cube(constants, unaries, couplings, use, b, core)
        count = len(log_likelihood)
        rows = np.empty((count, c), np.int8)
        for code in range(count):
            for t in range(c):
                rows[code, t] = (code >> t) & 1
        log_prior = _core_log_prior(rows, core, prior)
    else:
        info[INFO_METHOD] = METHOD_CORE_BALL
        radius, flips, sizes, log_likelihood, log_prior, recentres, hit = _core_ball(
            constants, unaries, couplings, use, prior, b, core, base, field, settings
        )
        info[INFO_RADIUS] = radius
        info[INFO_RECENTRES] = recentres
        if hit:
            info[INFO_RECENTRE_BACKSTOP] = 1
    return b, core, rows, flips, sizes, log_likelihood, log_prior, base, field, info


@kernel(
    overloads=(
        (
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.boolean, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def support_marginals(
    b: np.ndarray,
    core: np.ndarray,
    rows: np.ndarray,
    shell_flags: np.ndarray,
    log_likelihood: np.ndarray,
    log_prior: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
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


@kernel(
    overloads=(
        (
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 2, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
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
        # A centre-ALT founder is ALT exactly when it is not in the flip set.
        value = 1.0 - flipped[t] if b[i] else flipped[t]
        q[i] = min(1.0, max(0.0, value))
    return q, shell, boundary, probability


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.boolean, 1, "A", readonly=False),
            types.Array(types.float64, 3, "A", readonly=False),
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.boolean, 1, "A", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def site_release_marginals(
    gl: np.ndarray, observed: np.ndarray, weights: np.ndarray, cohort: np.ndarray, settings: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    """``cohort`` float64[N, 2]: the samples' cohort homozygote shares at the site, the law of the background state
    (a copy no founder explains). ``site_marginals`` with the carrier support split into its count (samples more likely than
    not carrying the founder, by more than the 1/2 band) and its mass (summed carrier
    probabilities), plus the number of carrier decisions inside the 1/2 band; returns (q, count,
    mass, shell, info, boundary, inside)."""
    k = weights.shape[1] - 1
    half_band = settings[SETTING_HALF_BAND]
    info: np.ndarray = np.zeros(INFO_FIELDS, np.int64)
    if k <= settings[SETTING_EXACT_BITS]:
        q, count, mass, _, inside = _exact_feedback(gl, observed, weights, cohort, half_band)
        info[INFO_METHOD] = METHOD_CUBE
        info[INFO_CORE] = -1
        return q, count, mass, np.zeros(k), info, 0.0, inside
    constants, unaries, couplings, use, count, mass, inside = _feedback_quadratics(
        gl, observed, weights, cohort, half_band
    )
    b, core, rows, flips, sizes, log_likelihood, log_prior, _, _, info = _compact_core_support(
        constants, unaries, couplings, use, np.zeros(k), settings
    )
    if info[INFO_METHOD] == METHOD_CORE_BALL:
        q, shell, boundary, _ = _ball_marginals(b, core, flips, sizes, info[INFO_RADIUS], log_likelihood, log_prior)
    else:
        q, shell, boundary, _ = support_marginals(
            b, core, rows, np.zeros(rows.shape, np.bool_), log_likelihood, log_prior
        )
    return q, count, mass, shell, info, boundary, inside


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.int64, 2, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def completion_site(
    evidence: np.ndarray,
    use: np.ndarray,
    weights: np.ndarray,
    pairs: np.ndarray,
    fixed: np.ndarray,
    unknown: np.ndarray,
    prior: np.ndarray,
    sensitivity_tolerance: float,
    settings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Uncertain-core support over the U > MAX_EXACT_BITS unresolved founders of a site.

    ``weights`` are per-sample probabilities of the unordered ``pairs``,
    ``fixed`` the called alleles and ``prior`` the log prior odds of the
    unresolved founders. Returns the mode, ordered uncertain core, sparse ball
    flips and sizes (empty for a bounded cube), each configuration's log
    likelihood sum_{n in use} log Q_n, diagnostics, and, when ``sensitivity_tolerance >= 0``, which used
    samples' log likelihood changes by more than it when one founder flips
    somewhere in the support. Every support row differs from the mode only in
    core bits and Q_n is affine in each bit, so the mode and its single core
    flips decide that.
    """
    constants, unaries, couplings = completion_quadratics(evidence, use, weights, pairs, fixed, unknown)
    b, core, _, flips, sizes, log_likelihood, _, base, field, info = _compact_core_support(
        constants, unaries, couplings, use, prior, settings
    )
    bits = len(unknown)
    c = len(core)
    n = len(evidence)
    sensitive: np.ndarray = np.zeros((bits, n), np.bool_)
    if sensitivity_tolerance >= 0.0:
        for sample in range(n):
            if not use[sample]:
                continue
            reference = base[sample]
            for i in range(bits):
                sign = 1.0 - 2.0 * b[i]
                change = math.log(max(reference + sign * field[sample, i], _TINY)) - math.log(max(reference, _TINY))
                if abs(change) > sensitivity_tolerance:
                    sensitive[i, sample] = True
                    continue
                for t in range(c):
                    j = core[t]
                    if j == i:
                        continue
                    other = 1.0 - 2.0 * b[j]
                    moved = reference + other * field[sample, j]
                    flipped = moved + sign * field[sample, i] + sign * other * couplings[sample, i, j]
                    change = math.log(max(flipped, _TINY)) - math.log(max(moved, _TINY))
                    if abs(change) > sensitivity_tolerance:
                        sensitive[i, sample] = True
                        break
    return b, core, flips, sizes, log_likelihood, info, sensitive


@kernel(
    overloads=(
        (
            types.float64,
            types.float64,
            types.float64,
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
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


def guard_mask(q: np.ndarray, shell: np.ndarray, threshold: float, settings: np.ndarray) -> np.ndarray:
    """``guard_withholds`` over arrays (bool, the shape of q)."""
    q = np.asarray(q, dtype=np.float64)
    shell = np.asarray(shell, dtype=np.float64)
    guard = settings[SETTING_SHELL_GUARD]
    alternate = (q >= threshold) & (q - guard * shell < threshold)
    reference = (1.0 - q >= threshold) & ((1.0 - q) - guard * shell < threshold)
    return (shell > 0.0) & (alternate | reference)


SUMMARY_FIELDS = (
    "core_cube_sites",
    "core_ball_sites",
    "bp_nonconverged",
    "ascent_backstop_hits",
    "recentre_backstop_hits",
    "complement_mode_sites",
    "multimodal_abstained",
)


def summary_counts(info: np.ndarray) -> tuple[int, ...]:
    """Per-site diagnostics (INFO_FIELDS x sites) -> counts in SUMMARY_FIELDS order."""
    info = np.asarray(info, dtype=np.int64).reshape(INFO_FIELDS, -1)
    method = info[INFO_METHOD]
    return (
        int(np.sum(method == METHOD_CORE_CUBE)),
        int(np.sum(method == METHOD_CORE_BALL)),
        int(np.sum(info[INFO_BP_NONCONVERGED])),
        int(np.sum(info[INFO_ASCENT_BACKSTOP])),
        int(np.sum(info[INFO_RECENTRE_BACKSTOP])),
        int(np.sum(info[INFO_COMPLEMENT_MODE])),
        int(np.sum(info[INFO_MULTIMODAL])),
    )


def summarize_sites(
    info: np.ndarray, boundary: np.ndarray, withheld: np.ndarray
) -> dict[str, int | float | dict[int, int]]:
    """Per-component report of a context refit (sites by method, core sizes, backstops).

    info: int64[INFO_FIELDS, L] per-site diagnostics; boundary: float64[L] ball outermost-shell
    mass per site; withheld: int[L] guard-withheld releases per site.
    """
    info = np.asarray(info, dtype=np.int64)
    method = info[INFO_METHOD]
    core = info[INFO_CORE][method != METHOD_CUBE]
    ball = method == METHOD_CORE_BALL
    sizes, counts = np.unique(core, return_counts=True)
    return dict(
        cube_sites=int(np.sum(method == METHOD_CUBE)),
        core_cube_sites=int(np.sum(method == METHOD_CORE_CUBE)),
        core_ball_sites=int(np.sum(ball)),
        core_size_histogram={int(size): int(count) for size, count in zip(sizes, counts, strict=False)},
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
    "completion_quadratics",
    "completion_site",
    "guard_mask",
    "guard_withholds",
    "settings",
    "site_release_marginals",
    "summarize_sites",
    "summary_counts",
    "support_marginals",
]
