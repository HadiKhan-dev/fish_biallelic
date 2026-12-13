"""Shared founder-allele posterior at one site, without 2**m enumeration.

At one site the m free founder alleles b in {0, 1}^m are shared by every
sample. Each informative sample n contributes a positive quadratic
Q_n(b) = c_n + sum_i u_ni b_i + sum_{i<j} v_nij b_i b_j (its pair weights times
its genotype evidence, built with ``polynomials.add_dosage_term``). With
linear log-prior coefficients a (log prior odds; zero for a uniform prior),

    p(b) proportional to exp(a . b) * prod_n Q_n(b).

m <= MAX_EXACT_BITS: every configuration is enumerated (each caller's exact
code; local selection's context refit uses ``site_release_marginals``). Above that,
the uncertain core (Steps A-D in ``_compact_core_support`` / ``_compact_core_support_guarded``):

1. Step A (zero-evidence factorization): ``_active_bits`` identifies the exact
   0/1-swap-invariant mask of bits entering the prior or any used sample's
   quadratic. ``site_release_marginals`` passes ``factorize_inactive=True`` so
   zero-evidence bits are factored out of the core and emitted analytically as
   ``_logistic(prior[i])`` (exact 1/2 under a uniform prior, zero shell).
   ``completion_site`` passes ``factorize_inactive=False`` so uncarried bits stay
   inside ``core`` and 7-tuple ``METHOD_CORE_CUBE`` callers (``support_marginals``,
   ``len(core) <= MAX_EXACT_BITS``) reconstruct exact 1/2 marginals without freezing
   them to the mode ``b`` (whereas ``METHOD_CORE_BALL`` truncates at radius
   ``r < len(core)``, so only ``site_release_marginals`` with
   ``factorize_inactive=True`` guarantees exact 1/2 across arbitrary ``K <= 30``).
2. Mode & Step B (per-component complement search): deterministic loopy belief
   propagation with one factor per sample (using the preserved signed pairwise
   expression in ``_loopy_bp``, or log-space ``_loopy_bp_guarded`` under
   cancellation guard), thresholded at 1/2; steepest single/pair-flip ascent from
   that start and from its full allele complement, keeping the better optimum and
   recording the other in ``cand_b[0]``. Then ``_component_masks`` builds
   deduplicated size >= 3 connected components on the 0/1-swap-invariant discrete
   Hessian interaction graph ``|pair[i, j] - single[i] - single[j]|`` at both
   ``_COMPONENT_INTERACTION_NATS`` (0.05 nats) and
   ``_STRONG_COMPONENT_INTERACTION_NATS`` (1.5 nats, preventing weak bridge
   samples from merging disconnected cliques). Each component complement is
   ascended (testing full active complement ``1 - b`` whenever it does not
   already match ``cand_b[0]``), upgrading ``b`` (with one component rebuild) or
   recording competing local optima in ``cand_b``.
3. Step C (core enumeration & ball-recentre refresh): a founder is certain when
   its single flip and every pair flip cost more than ``SITE_CERTAIN_NATS`` at
   the mode. The remaining core is enumerated exactly as a cube when it has at
   most ``MAX_EXACT_BITS`` founders; otherwise over the Hamming ball around the
   core's mode (recentred until its centre is the ball maximum) of the largest
   radius within ``SITE_BALL_CONFIGURATIONS`` configurations (at least
   ``SITE_BALL_MINIMUM_RADIUS``). Whenever ``_core_ball*`` recentres, the
   pre-recentre local optimum is recorded in ``cand_b``, ascent and flip gains
   are refreshed, and the core is rebuilt (up to ``_MAX_CORE_REFRESHES`` times)
   so newly certain founders shrink out of the core and newly uncertain founders
   enter it.
4. Step D (carrier-mass + barrier multimodal gating): ``_detect_multimodal``
   checks every competing optimum in ``cand_b`` within ``multimodal_nats``
   (ln 999) of the final mode ``value``. A candidate flags ``INFO_MULTIMODAL``
   when (i) at least one active differing bit is a carried barrier witness
   (``carrier_mass[i] >= _MIN_MULTIMODAL_MASS`` and both ``single[i]`` and
   ``cand_single[idx, i]`` lie below ``-SITE_IMPROVEMENT``), excluding uncarried,
   weak-only, and 50/50-tied sites from falsely abstaining on their own, AND
   (ii) the candidate is not covered by the enumerated support (at least one
   required active differing bit with a barrier in either basin lies outside
   ``core``, or in ``METHOD_CORE_BALL`` the count of required active differing
   bits exceeds ``radius``). Every required active differing bit (regardless of
   ``carrier_mass``) is marked in ``multimodal_bits``, and
   ``site_release_marginals`` symmetrizes those marginals to exact 1/2 (shell 0)
   while callers abstain from releasing at ``INFO_MULTIMODAL`` sites.
5. Certain founders take their mode allele, core founders their marginal over
   the enumerated support. In the ball, a release is withheld when the marginal
   lies within ``SITE_SHELL_GUARD`` x (weight of the outermost-shell
   configurations that flip the founder) of the release threshold
   (``guard_withholds``).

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
_LOG_TINY = math.log(_TINY)
# Minimum expected carrier mass for a founder to qualify as multimodal-trapped (excludes uncarried/tail noise).
_MIN_MULTIMODAL_MASS = 0.25
# Minimum discrete Hessian interaction |pair[i, j] - single[i] - single[j]| (nats) connecting active founders
# in the 0/1-swap-invariant interaction graph for per-component complement search.
_COMPONENT_INTERACTION_NATS = 0.05
# Strong-barrier interaction threshold (nats): edges below this cannot trap a multi-nat barrier, so decomposing
# at both thresholds prevents a weak bridge sample from merging disconnected cliques and hiding a multimodal basin.
_STRONG_COMPONENT_INTERACTION_NATS = 1.5
# Maximum ball-recentre core refreshes per site (within SETTING_RECENTRE_BACKSTOP).
_MAX_CORE_REFRESHES = 2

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
        value = 0.0
        for a in range(sizes[config]):
            value += signed_prior[flips[config, a]]
        log_prior[config] = value
    s_field = np.empty(c, np.float64)
    s_coup = np.empty((c, c), np.float64)
    pair_val = np.empty((c, c), np.float64)
    for sample in range(n):
        if not use[sample]:
            continue
        reference = base[sample]
        log_reference = math.log(max(reference, _TINY))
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
                t0 = flips[config, 0]
                t1 = flips[config, 1]
                t2 = flips[config, 2]
                value = pair_val[t0, t1] + s_field[t2] + s_coup[t2, t0] + s_coup[t2, t1]
            else:
                value = pair_val[flips[config, 0], flips[config, 1]]
                for a in range(2, sz):
                    ta = flips[config, a]
                    value += s_field[ta]
                    for d in range(a):
                        value += s_coup[ta, flips[config, d]]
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
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _active_bits(unaries, couplings, use, prior):
    """Exact 0/1-swap-invariant mask of bits that enter the prior or at least one used sample's quadratic."""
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


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _interaction_components(single, pair, active_bit, threshold):
    """Connected components of the 0/1-swap-invariant Hessian interaction graph on active founders."""
    m = len(single)
    adj = np.zeros((m, m), np.bool_)
    for i in range(m):
        if not active_bit[i]:
            continue
        for j in range(i + 1, m):
            if not active_bit[j]:
                continue
            if abs(pair[i, j] - single[i] - single[j]) > threshold:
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
        tail = 0
        queue[tail] = root
        tail += 1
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


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _component_masks(single, pair, active_bit):
    """Deduplicated size >= 3 component masks from both weak (0.05) and strong (1.5) Hessian thresholds."""
    m = len(single)
    max_masks = 2 * (m // 3)
    if max_masks < 1:
        return np.zeros((0, m), np.bool_), np.zeros(0, np.int64), 0
    masks = np.zeros((max_masks, m), np.bool_)
    mask_sizes = np.zeros(max_masks, np.int64)
    n_masks = 0
    for pass_idx in range(2):
        threshold = _COMPONENT_INTERACTION_NATS if pass_idx == 0 else _STRONG_COMPONENT_INTERACTION_NATS
        comp_id, comp_sizes, n_comps = _interaction_components(single, pair, active_bit, threshold)
        for cid in range(n_comps):
            sz = comp_sizes[cid]
            if sz < 3:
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


@kernel(
    overloads=(
        (
            types.Array(types.int64, 2, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.int64,
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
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


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.boolean,
        ),
    ),
    cache=True,
    nogil=True,
)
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
    overloads=tuple(
        (
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.float64,
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=mass_ro),
            types.Array(types.int64, 2, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.int64,
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False),
        )
        for mass_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def _detect_multimodal(
    b,
    single,
    value,
    core,
    active_bit,
    carrier_mass,
    cand_b,
    cand_single,
    cand_vals,
    n_cands,
    method,
    radius,
    settings,
):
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


@kernel(
    overloads=tuple(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=mass_ro),
            types.Array(types.float64, 1, "C", readonly=False),
            fac_t,
        )
        for mass_ro in (False, True)
        for fac_t in (types.boolean, types.Omitted(True))
    ),
    cache=True,
    nogil=True,
)
def _compact_core_support(constants, unaries, couplings, use, prior, carrier_mass, settings, factorize_inactive=True):
    """Uncertain-core support of p(b) ~ exp(prior . b) prod_n Q_n(b) for m > MAX_EXACT_BITS.

    The cube returns dense rows; the ball returns only sparse flips and sizes.
    The unused representation is empty. Both return absolute log likelihoods,
    core log priors, base/field at b, diagnostics, active-bit mask, and multimodal-bit mask.
    INFO_MULTIMODAL forbids a site release.
    """
    n, m = unaries.shape
    info: np.ndarray = np.zeros(INFO_FIELDS, np.int64)
    improvement = settings[SETTING_IMPROVEMENT]
    # Step A: exact 0/1-equivariant zero-evidence bit factorization.
    active_bit, n_active = _active_bits(unaries, couplings, use, prior)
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
    if value_o > value + improvement:
        # The complement start's optimum replaces the BP start's only when better by more than
        # the improvement quantum (equal optima by symmetry keep the BP start's).
        b, other = other, b
        base = base_o
        field = field_o
        single, single_o = single_o, single
        pair = pair_o
        value, value_o = value_o, value
        info[INFO_COMPLEMENT_MODE] = 1
    # Step B: per-component / clique complement search on the 0/1-swap-invariant interaction graph
    # at both weak (0.05 nats) and strong (1.5 nats) Hessian interaction thresholds.
    cap = 4 * (m // 3) + _MAX_CORE_REFRESHES + 4
    cand_b = np.empty((cap, m), np.int64)
    cand_single = np.empty((cap, m), np.float64)
    cand_vals = np.empty(cap, np.float64)
    for i in range(m):
        cand_b[0, i] = other[i]
        cand_single[0, i] = single_o[i]
    cand_vals[0] = value_o
    n_cands = np.int64(1)
    fac = np.bool_(factorize_inactive)
    rebuilt = False
    while True:
        masks, mask_sizes, n_masks = _component_masks(single, pair, active_bit)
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
            cand, base_c, field_c, single_c, pair_c, val_c, steps_c, backstop_c = _ascended(
                constants, unaries, couplings, use, prior, cand_start, settings
            )
            info[INFO_ASCENT_STEPS] += steps_c
            if backstop_c:
                info[INFO_ASCENT_BACKSTOP] = 1
            if val_c > value + improvement:
                n_cands = _store_candidate(cand_b, cand_single, cand_vals, n_cands, b, single, value)
                b = cand
                base = base_c
                field = field_c
                single = single_c
                pair = pair_c
                value = val_c
                any_upgraded = True
            else:
                n_cands = _store_candidate(cand_b, cand_single, cand_vals, n_cands, cand, single_c, val_c)
        if any_upgraded and not rebuilt:
            rebuilt = True
        else:
            break
    # Step C: core enumeration with ball-recentre core refresh (capped at _MAX_CORE_REFRESHES).
    core = _build_active_core(single, pair, active_bit, settings, fac)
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
            log_likelihood = _core_cube(constants, unaries, couplings, use, b, core)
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
            remaining = recentre_limit - total_recentres
            ball_settings[SETTING_RECENTRE_BACKSTOP] = float(remaining if remaining > 0 else 0)
        else:
            ball_settings = settings
        b_before = b.copy()
        single_before = single.copy()
        value_before = value
        radius, flips, sizes, log_likelihood, log_prior, recentres, hit = _core_ball(
            constants, unaries, couplings, use, prior, b, core, base, field, ball_settings
        )
        info[INFO_RADIUS] = radius
        total_recentres += recentres
        info[INFO_RECENTRES] = total_recentres
        if recentres > 0:
            n_cands = _store_candidate(cand_b, cand_single, cand_vals, n_cands, b_before, single_before, value_before)
        if hit:
            info[INFO_RECENTRE_BACKSTOP] = 1
            if recentres > 0:
                _flip_gains(couplings, use, prior, b, base, field, single, pair)
                value = _log_posterior(base, use, prior, b)
            break
        if recentres == 0:
            break
        if refreshes >= _MAX_CORE_REFRESHES:
            _flip_gains(couplings, use, prior, b, base, field, single, pair)
            value = _log_posterior(base, use, prior, b)
            break
        steps_r, backstop_r = _ascend(constants, unaries, couplings, use, prior, b, base, field, single, pair, settings)
        info[INFO_ASCENT_STEPS] += steps_r
        if backstop_r:
            info[INFO_ASCENT_BACKSTOP] = 1
        value = _log_posterior(base, use, prior, b)
        new_core = _build_active_core(single, pair, active_bit, settings, fac)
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
    # Step D: carrier-mass + barrier multimodal test against the final mode and support.
    flagged, multimodal_bits = _detect_multimodal(
        b,
        single,
        value,
        core,
        active_bit,
        carrier_mass,
        cand_b,
        cand_single,
        cand_vals,
        n_cands,
        info[INFO_METHOD],
        info[INFO_RADIUS],
        settings,
    )
    if flagged:
        info[INFO_MULTIMODAL] = 1
    return b, core, rows, flips, sizes, log_likelihood, log_prior, base, field, info, active_bit, multimodal_bits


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


@kernel(overloads=((types.float64,),), cache=True, inline="always", nogil=True)
def _log_sigmoid(x):
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


@kernel(overloads=((types.float64, types.float64),), cache=True, inline="always", nogil=True)
def _lse2(a, b):
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


@kernel(overloads=((types.float64, types.float64, types.float64),), cache=True, inline="always", nogil=True)
def _lse_acc(m, s, term):
    if term == -np.inf:
        return m, s
    if m == -np.inf:
        return term, 1.0
    if term > m:
        return term, s * math.exp(m - term) + 1.0
    return m, s + math.exp(term - m)


@kernel(
    overloads=(
        (
            types.float64,
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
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


@kernel(
    overloads=(
        (
            types.float64,
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.int64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _log_q_bp_pair_safe(log_c0, log_u0, log_u1, log_eu, log_p_terms, log_ep, log_p, log_q, bit_i):
    """Exact log-space (log E[Q_s | b_i = 0], log E[Q_s | b_i = 1]) in one shared (j, k) != i pass,
    floored at _LOG_TINY (zero cancellation/underflow)."""
    m = len(log_p)
    m_base = -np.inf
    s_base = 0.0
    if log_c0 > -np.inf:
        m_base, s_base = _lse_acc(m_base, s_base, log_c0)
    for j in range(m):
        if j != bit_i and log_eu[j] > -np.inf:
            m_base, s_base = _lse_acc(m_base, s_base, log_eu[j])
    for j in range(m):
        if j == bit_i:
            continue
        for k in range(j + 1, m):
            if k == bit_i:
                continue
            if log_ep[j, k] > -np.inf:
                m_base, s_base = _lse_acc(m_base, s_base, log_ep[j, k])
    m0, s0 = m_base, s_base
    m1, s1 = m_base, s_base
    if log_u0[bit_i] > -np.inf:
        m0, s0 = _lse_acc(m0, s0, log_u0[bit_i])
    if log_u1[bit_i] > -np.inf:
        m1, s1 = _lse_acc(m1, s1, log_u1[bit_i])
    for j in range(m):
        if j == bit_i:
            continue
        lo = bit_i if bit_i < j else j
        hi = j if bit_i < j else bit_i
        lp0 = log_p_terms[lo, hi, 0]
        lp1 = log_p_terms[lo, hi, 1]
        lp2 = log_p_terms[lo, hi, 2]
        if lp0 > -np.inf:
            m0, s0 = _lse_acc(m0, s0, log_q[j] + lp0)
        if lp1 > -np.inf:
            m0, s0 = _lse_acc(m0, s0, log_p[j] + lp1)
            m1, s1 = _lse_acc(m1, s1, log_q[j] + lp1)
        if lp2 > -np.inf:
            m1, s1 = _lse_acc(m1, s1, log_p[j] + lp2)
    if s0 <= 0.0:
        log_abs = _LOG_TINY
    else:
        v0 = m0 + math.log(s0)
        log_abs = v0 if v0 > _LOG_TINY else _LOG_TINY
    if s1 <= 0.0:
        log_pres = _LOG_TINY
    else:
        v1 = m1 + math.log(s1)
        log_pres = v1 if v1 > _LOG_TINY else _LOG_TINY
    return log_abs, log_pres


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.boolean, 1, "A", readonly=False),
        ),
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _feedback_needs_guard(gl, observed):
    """True iff any observed informative sample has min(e) < POLYNOMIAL_CANCELLATION * max(e)."""
    e = np.empty(3)
    for sample in range(len(observed)):
        if not observed[sample]:
            continue
        if not _feedback_evidence(gl[sample], e):
            continue
        lo = e[0]
        if e[1] < lo:
            lo = e[1]
        if e[2] < lo:
            lo = e[2]
        hi = e[0]
        if e[1] > hi:
            hi = e[1]
        if e[2] > hi:
            hi = e[2]
        if lo < POLYNOMIAL_CANCELLATION * hi:
            return True
    return False


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _completion_needs_guard(evidence, use):
    """True iff any used completion sample has min(e) < POLYNOMIAL_CANCELLATION * max(e)."""
    for sample in range(len(use)):
        if not use[sample]:
            continue
        e0 = evidence[sample, 0]
        e1 = evidence[sample, 1]
        e2 = evidence[sample, 2]
        lo = e0
        if e1 < lo:
            lo = e1
        if e2 < lo:
            lo = e2
        hi = e0
        if e1 > hi:
            hi = e1
        if e2 > hi:
            hi = e2
        if lo < POLYNOMIAL_CANCELLATION * hi:
            return True
    return False


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.boolean, 1, "A", readonly=False),
            types.Array(types.float64, 3, "A", readonly=False),
            types.Array(types.float64, 2, "A", readonly=False),
        ),
        (
            types.Array(types.float64, 2, "A", readonly=False),
            types.Array(types.boolean, 1, "A", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "A", readonly=False),
        ),
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _feedback_positive_terms(gl, observed, weights, cohort):
    """Build exact non-negative (c0, u_pos, p_pos, scales) for site_release_marginals (zero subtraction)."""
    n, s, _ = weights.shape
    k = s - 1
    c0 = np.zeros(n)
    u_pos = np.zeros((n, k, 2))
    p_pos = np.zeros((n, k, k, 3))
    scales = np.zeros(n)
    e = np.empty(3)
    for sample in range(n):
        if not observed[sample]:
            continue
        if not _feedback_evidence(gl[sample], e):
            continue
        w = weights[sample]
        hi = e[0]
        if e[1] > hi:
            hi = e[1]
        if e[2] > hi:
            hi = e[2]
        w_sum = 0.0
        for i in range(s):
            for j in range(s):
                w_sum += w[i, j]
        scales[sample] = hi * w_sum
        q0 = cohort[sample, 0]
        q2 = cohort[sample, 1]
        q1 = max(0.0, 1.0 - q0 - q2)
        q_bg = q2 + 0.5 * q1
        c0[sample] = w[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2])
        f0 = (1.0 - q_bg) * e[0] + q_bg * e[1]
        f1 = (1.0 - q_bg) * e[1] + q_bg * e[2]
        for i in range(k):
            mass_bg = w[i, k] + w[k, i]
            u_pos[sample, i, 0] += mass_bg * f0 + w[i, i] * e[0]
            u_pos[sample, i, 1] += mass_bg * f1 + w[i, i] * e[2]
            for j in range(i + 1, k):
                mass = w[i, j] + w[j, i]
                p_pos[sample, i, j, 0] = mass * e[0]
                p_pos[sample, i, j, 1] = mass * e[1]
                p_pos[sample, i, j, 2] = mass * e[2]
    return c0, u_pos, p_pos, scales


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
def _completion_positive_terms(evidence, use, weights, pairs, fixed, unknown):
    """Build exact non-negative (c0, u_pos, p_pos, scales) for completion_site (zero subtraction)."""
    n = len(evidence)
    bits = len(unknown)
    bit_index = unknown_bit_index(len(fixed), unknown)
    c0 = np.zeros(n)
    u_pos = np.zeros((n, bits, 2))
    p_pos = np.zeros((n, bits, bits, 3))
    scales = np.zeros(n)
    for sample in range(n):
        if not use[sample]:
            continue
        e0 = evidence[sample, 0]
        e1 = evidence[sample, 1]
        e2 = evidence[sample, 2]
        hi = e0
        if e1 > hi:
            hi = e1
        if e2 > hi:
            hi = e2
        w_sum = 0.0
        for state in range(len(pairs)):
            mass = weights[sample, state]
            w_sum += mass
            first, second = pairs[state]
            a = bit_index[first]
            b_idx = bit_index[second]
            if first == second:
                if a >= 0:
                    u_pos[sample, a, 0] += mass * e0
                    u_pos[sample, a, 1] += mass * e2
                else:
                    c0[sample] += mass * (e2 if fixed[first] else e0)
            elif a >= 0 and b_idx >= 0:
                lo = a if a < b_idx else b_idx
                hi_i = b_idx if a < b_idx else a
                p_pos[sample, lo, hi_i, 0] += mass * e0
                p_pos[sample, lo, hi_i, 1] += mass * e1
                p_pos[sample, lo, hi_i, 2] += mass * e2
            elif a >= 0:
                fb = fixed[second]
                u_pos[sample, a, 0] += mass * (e1 if fb else e0)
                u_pos[sample, a, 1] += mass * (e2 if fb else e1)
            elif b_idx >= 0:
                fa = fixed[first]
                u_pos[sample, b_idx, 0] += mass * (e1 if fa else e0)
                u_pos[sample, b_idx, 1] += mass * (e2 if fa else e1)
            else:
                d = fixed[first] + fixed[second]
                c0[sample] += mass * (e2 if d == 2 else (e1 if d == 1 else e0))
        scales[sample] = hi * w_sum
    return c0, u_pos, p_pos, scales


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _loopy_bp_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, settings):
    """Damped loopy BP with exact log-space fallback whenever polynomial terms risk cancellation."""
    n, m = unaries.shape
    damping = settings[SETTING_BP_DAMPING]
    tolerance = settings[SETTING_BP_TOLERANCE]
    message = np.zeros((n, m))
    total = prior.copy()
    belief = np.empty(m)
    field = np.empty(m)
    log_p = np.empty(m)
    log_q = np.empty(m)
    log_u0 = np.empty(m)
    log_u1 = np.empty(m)
    log_eu = np.empty(m)
    log_p_terms = np.empty((m, m, 3))
    log_ep = np.empty((m, m))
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
            guard = POLYNOMIAL_CANCELLATION * scales[sample]
            have_logs = False
            log_c0 = -np.inf
            for i in range(m):
                absent = constants[sample] + linear - unaries[sample, i] * belief[i] + (pairwise - belief[i] * field[i])
                present = absent + unaries[sample, i] + field[i]
                if absent < guard or present < guard:
                    if not have_logs:
                        c0_s = c0[sample]
                        log_c0 = math.log(c0_s) if c0_s > 0.0 else -np.inf
                        for j in range(m):
                            xj = total[j] - message[sample, j]
                            lpj = _log_sigmoid(xj)
                            lqj = _log_sigmoid(-xj)
                            log_p[j] = lpj
                            log_q[j] = lqj
                            u0 = u_pos[sample, j, 0]
                            u1 = u_pos[sample, j, 1]
                            lu0 = math.log(u0) if u0 > 0.0 else -np.inf
                            lu1 = math.log(u1) if u1 > 0.0 else -np.inf
                            log_u0[j] = lu0
                            log_u1[j] = lu1
                            t0 = lqj + lu0 if lu0 > -np.inf else -np.inf
                            t1 = lpj + lu1 if lu1 > -np.inf else -np.inf
                            log_eu[j] = _lse2(t0, t1)
                        for j in range(m):
                            lpj = log_p[j]
                            lqj = log_q[j]
                            for k in range(j + 1, m):
                                lpk = log_p[k]
                                lqk = log_q[k]
                                p0 = p_pos[sample, j, k, 0]
                                p1 = p_pos[sample, j, k, 1]
                                p2 = p_pos[sample, j, k, 2]
                                lp0 = math.log(p0) if p0 > 0.0 else -np.inf
                                lp1 = math.log(p1) if p1 > 0.0 else -np.inf
                                lp2 = math.log(p2) if p2 > 0.0 else -np.inf
                                log_p_terms[j, k, 0] = lp0
                                log_p_terms[j, k, 1] = lp1
                                log_p_terms[j, k, 2] = lp2
                                acc_ep = lqj + lqk + lp0 if lp0 > -np.inf else -np.inf
                                if lp1 > -np.inf:
                                    acc_ep = _lse2(acc_ep, _lse2(lqj + lpk, lpj + lqk) + lp1)
                                if lp2 > -np.inf:
                                    acc_ep = _lse2(acc_ep, lpj + lpk + lp2)
                                log_ep[j, k] = acc_ep
                        have_logs = True
                    log_abs, log_pres = _log_q_bp_pair_safe(
                        log_c0, log_u0, log_u1, log_eu, log_p_terms, log_ep, log_p, log_q, i
                    )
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


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _local_fields_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, b, base, field):
    """Exact local fields and cancellation-guarded base[n] = Q_n(b)."""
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
        if value < POLYNOMIAL_CANCELLATION * scales[sample]:
            value = _eval_positive(c0[sample], u_pos[sample], p_pos[sample], b)
        base[sample] = value


@kernel(
    overloads=(
        (
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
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
def _flip_gains_guarded(couplings, c0, u_pos, p_pos, scales, use, prior, b, base, field, single, pair):
    """Cancellation-guarded single- and pair-flip log-posterior gains at b."""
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
        guard = POLYNOMIAL_CANCELLATION * scales[sample]
        for i in range(m):
            sign = 1.0 - 2.0 * b[i]
            raw_flipped = reference + sign * field[sample, i]
            if raw_flipped < guard:
                b[i] = 1 - b[i]
                flipped = _eval_positive(c0[sample], u_pos[sample], p_pos[sample], b)
                b[i] = 1 - b[i]
            else:
                flipped = raw_flipped
            single[i] += math.log(max(flipped, _TINY)) - log_reference
            for j in range(i + 1, m):
                other = 1.0 - 2.0 * b[j]
                value = raw_flipped + other * field[sample, j] + sign * other * couplings[sample, i, j]
                if value < guard:
                    b[i] = 1 - b[i]
                    b[j] = 1 - b[j]
                    value = _eval_positive(c0[sample], u_pos[sample], p_pos[sample], b)
                    b[j] = 1 - b[j]
                    b[i] = 1 - b[i]
                pair[i, j] += math.log(max(value, _TINY)) - log_reference


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _ascended_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, start, settings):
    """Steepest single/pair-flip ascent from ``start`` with exact non-negative cancellation guard."""
    n, m = unaries.shape
    b = start.copy()
    base = np.zeros(n)
    field = np.zeros((n, m))
    single = np.empty(m)
    pair = np.zeros((m, m))
    limit = int(settings[SETTING_ASCENT_BACKSTOP])
    improvement = settings[SETTING_IMPROVEMENT]
    reverse = settings[SETTING_REVERSE] > 0.5
    steps = 0
    backstop = False
    while True:
        _local_fields_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, b, base, field)
        _flip_gains_guarded(couplings, c0, u_pos, p_pos, scales, use, prior, b, base, field, single, pair)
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
    return b, base, field, single, pair, _log_posterior(base, use, prior, b), steps, backstop


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _core_cube_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, b, core):
    """Cancellation-guarded log likelihood of every core assignment, non-core bits fixed at b."""
    n, m = unaries.shape
    c = len(core)
    count = 1 << c
    inside = np.zeros(m, np.bool_)
    for t in range(c):
        inside[core[t]] = True
    log_likelihood = np.zeros(count)
    unary = np.empty(c)
    coupling = np.zeros((c, c))
    b_tmp = b.copy()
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
        guard = POLYNOMIAL_CANCELLATION * scales[sample]
        for code in range(count):
            val = values[code]
            if val < guard:
                for t in range(c):
                    b_tmp[core[t]] = (code >> t) & 1
                val = _eval_positive(c0[sample], u_pos[sample], p_pos[sample], b_tmp)
            log_likelihood[code] += math.log(max(val, _TINY))
        for t in range(c):
            b_tmp[core[t]] = b[core[t]]
    return log_likelihood


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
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
def _core_ball_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, b, core, base, field, settings):
    """Recentred sparse Hamming ball with exact non-negative cancellation guard."""
    radius = ball_radius(len(core), settings)
    limit = int(settings[SETTING_RECENTRE_BACKSTOP])
    flips, sizes = _ball_flips(len(core), radius)
    count = len(sizes)
    n = len(base)
    log_likelihood = np.empty(count)
    log_prior = np.empty(count)
    recentres = 0
    backstop = False
    improvement = settings[SETTING_IMPROVEMENT]
    c = len(core)
    core_sign = np.empty(c, np.float64)
    signed_prior = np.empty(c, np.float64)
    s_field = np.empty(c, np.float64)
    s_coup = np.empty((c, c), np.float64)
    pair_val = np.empty((c, c), np.float64)
    while True:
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
        for sample in range(n):
            if not use[sample]:
                continue
            reference = base[sample]
            log_reference = math.log(max(reference, _TINY))
            guard = POLYNOMIAL_CANCELLATION * scales[sample]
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
                    t0 = flips[config, 0]
                    t1 = flips[config, 1]
                    t2 = flips[config, 2]
                    value = pair_val[t0, t1] + s_field[t2] + s_coup[t2, t0] + s_coup[t2, t1]
                else:
                    value = pair_val[flips[config, 0], flips[config, 1]]
                    for a in range(2, sz):
                        ta = flips[config, a]
                        value += s_field[ta]
                        for d in range(a):
                            value += s_coup[ta, flips[config, d]]
                if value < guard:
                    for a in range(sz):
                        i = core[flips[config, a]]
                        b[i] = 1 - b[i]
                    value = _eval_positive(c0[sample], u_pos[sample], p_pos[sample], b)
                    for a in range(sz):
                        i = core[flips[config, a]]
                        b[i] = 1 - b[i]
                log_likelihood[config] += math.log(max(value, _TINY)) - log_reference
        largest = 0.0
        for config in range(1, count):
            val = log_likelihood[config] + log_prior[config]
            if val > largest:
                largest = val
        best = 0
        if largest > improvement:
            for config in range(1, count):
                if log_likelihood[config] + log_prior[config] >= largest - improvement:
                    best = config
                    break
            if settings[SETTING_REVERSE] > 0.5:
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
        _local_fields_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, b, base, field)
    centre = 0.0
    for sample in range(n):
        if use[sample]:
            centre += math.log(max(base[sample], _TINY))
    for config in range(count):
        log_likelihood[config] += centre
    log_prior = _ball_log_prior(b, core, flips, sizes, prior)
    return radius, flips, sizes, log_likelihood, log_prior, recentres, backstop


@kernel(
    overloads=tuple(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=mass_ro),
            types.Array(types.float64, 1, "C", readonly=False),
            fac_t,
        )
        for mass_ro in (False, True)
        for fac_t in (types.boolean, types.Omitted(True))
    ),
    cache=True,
    nogil=True,
)
def _compact_core_support_guarded(
    constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, carrier_mass, settings, factorize_inactive=True
):
    """Cancellation-guarded uncertain-core support used when any sample has min(e) < POLYNOMIAL_CANCELLATION * max(e)."""
    n, m = unaries.shape
    info: np.ndarray = np.zeros(INFO_FIELDS, np.int64)
    improvement = settings[SETTING_IMPROVEMENT]
    # Step A: exact 0/1-equivariant zero-evidence bit factorization.
    active_bit, n_active = _active_bits(unaries, couplings, use, prior)
    total, converged, _ = _loopy_bp_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, settings)
    if not converged:
        info[INFO_BP_NONCONVERGED] = 1
    start = np.zeros(m, np.int64)
    reverse = settings[SETTING_REVERSE] > 0.5
    for i in range(m):
        if total[i] > 0.0 or (reverse and total[i] == 0.0):
            start[i] = 1
    b, base, field, single, pair, value, steps, backstop = _ascended_guarded(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, start, settings
    )
    other, base_o, field_o, single_o, pair_o, value_o, steps_o, backstop_o = _ascended_guarded(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, 1 - start, settings
    )
    info[INFO_ASCENT_STEPS] = steps + steps_o
    if backstop or backstop_o:
        info[INFO_ASCENT_BACKSTOP] = 1
    if value_o > value + improvement:
        b, other = other, b
        base = base_o
        field = field_o
        single, single_o = single_o, single
        pair = pair_o
        value, value_o = value_o, value
        info[INFO_COMPLEMENT_MODE] = 1
    # Step B: per-component / clique complement search on the 0/1-swap-invariant interaction graph
    # at both weak (0.05 nats) and strong (1.5 nats) Hessian interaction thresholds.
    cap = 4 * (m // 3) + _MAX_CORE_REFRESHES + 4
    cand_b = np.empty((cap, m), np.int64)
    cand_single = np.empty((cap, m), np.float64)
    cand_vals = np.empty(cap, np.float64)
    for i in range(m):
        cand_b[0, i] = other[i]
        cand_single[0, i] = single_o[i]
    cand_vals[0] = value_o
    n_cands = np.int64(1)
    fac = np.bool_(factorize_inactive)
    rebuilt = False
    while True:
        masks, mask_sizes, n_masks = _component_masks(single, pair, active_bit)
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
            cand, base_c, field_c, single_c, pair_c, val_c, steps_c, backstop_c = _ascended_guarded(
                constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, cand_start, settings
            )
            info[INFO_ASCENT_STEPS] += steps_c
            if backstop_c:
                info[INFO_ASCENT_BACKSTOP] = 1
            if val_c > value + improvement:
                n_cands = _store_candidate(cand_b, cand_single, cand_vals, n_cands, b, single, value)
                b = cand
                base = base_c
                field = field_c
                single = single_c
                pair = pair_c
                value = val_c
                any_upgraded = True
            else:
                n_cands = _store_candidate(cand_b, cand_single, cand_vals, n_cands, cand, single_c, val_c)
        if any_upgraded and not rebuilt:
            rebuilt = True
        else:
            break
    # Step C: core enumeration with ball-recentre core refresh (capped at _MAX_CORE_REFRESHES).
    core = _build_active_core(single, pair, active_bit, settings, fac)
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
            log_likelihood = _core_cube_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, b, core)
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
            remaining = recentre_limit - total_recentres
            ball_settings[SETTING_RECENTRE_BACKSTOP] = float(remaining if remaining > 0 else 0)
        else:
            ball_settings = settings
        b_before = b.copy()
        single_before = single.copy()
        value_before = value
        radius, flips, sizes, log_likelihood, log_prior, recentres, hit = _core_ball_guarded(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, b, core, base, field, ball_settings
        )
        info[INFO_RADIUS] = radius
        total_recentres += recentres
        info[INFO_RECENTRES] = total_recentres
        if recentres > 0:
            n_cands = _store_candidate(cand_b, cand_single, cand_vals, n_cands, b_before, single_before, value_before)
        if hit:
            info[INFO_RECENTRE_BACKSTOP] = 1
            if recentres > 0:
                _flip_gains_guarded(couplings, c0, u_pos, p_pos, scales, use, prior, b, base, field, single, pair)
                value = _log_posterior(base, use, prior, b)
            break
        if recentres == 0:
            break
        if refreshes >= _MAX_CORE_REFRESHES:
            _flip_gains_guarded(couplings, c0, u_pos, p_pos, scales, use, prior, b, base, field, single, pair)
            value = _log_posterior(base, use, prior, b)
            break
        b, base, field, single, pair, value, steps_r, backstop_r = _ascended_guarded(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, b, settings
        )
        info[INFO_ASCENT_STEPS] += steps_r
        if backstop_r:
            info[INFO_ASCENT_BACKSTOP] = 1
        new_core = _build_active_core(single, pair, active_bit, settings, fac)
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
    # Step D: carrier-mass + barrier multimodal test against the final mode and support.
    flagged, multimodal_bits = _detect_multimodal(
        b,
        single,
        value,
        core,
        active_bit,
        carrier_mass,
        cand_b,
        cand_single,
        cand_vals,
        n_cands,
        info[INFO_METHOD],
        info[INFO_RADIUS],
        settings,
    )
    if flagged:
        info[INFO_MULTIMODAL] = 1
    return b, core, rows, flips, sizes, log_likelihood, log_prior, base, field, info, active_bit, multimodal_bits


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
    prior = np.zeros(k)
    if _feedback_needs_guard(gl, observed):
        c0, u_pos, p_pos, scales = _feedback_positive_terms(gl, observed, weights, cohort)
        b, core, rows, flips, sizes, log_likelihood, log_prior, _, _, info, active_bit, multimodal_bits = (
            _compact_core_support_guarded(
                constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, mass, settings, np.bool_(True)
            )
        )
    else:
        b, core, rows, flips, sizes, log_likelihood, log_prior, _, _, info, active_bit, multimodal_bits = (
            _compact_core_support(constants, unaries, couplings, use, prior, mass, settings, np.bool_(True))
        )
    if info[INFO_METHOD] == METHOD_CORE_BALL:
        q, shell, boundary, _ = _ball_marginals(b, core, flips, sizes, info[INFO_RADIUS], log_likelihood, log_prior)
    else:
        q, shell, boundary, _ = support_marginals(
            b, core, rows, np.zeros(rows.shape, np.bool_), log_likelihood, log_prior
        )
    for i in range(k):
        if not active_bit[i]:
            q[i] = _logistic(prior[i])
            shell[i] = 0.0
        elif multimodal_bits[i]:
            q[i] = 0.5
            shell[i] = 0.0
    return q, count, mass, shell, info, boundary, inside


@kernel(
    overloads=(
        (
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.boolean,
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _completion_sensitive_cube(
    constants, unaries, couplings, c0, u_pos, p_pos, scales, use, b, core, guarded, sensitivity_tolerance
):
    """Exact per-(founder, sample) flip sensitivity across every configuration of a core-cube support."""
    n, bits = unaries.shape
    c = len(core)
    count = 1 << c
    sensitive = np.zeros((bits, n), np.bool_)
    inside = np.zeros(bits, np.bool_)
    core_pos = np.full(bits, -1, np.int64)
    for t in range(c):
        inside[core[t]] = True
        core_pos[core[t]] = t
    unary = np.empty(c, np.float64)
    coupling = np.zeros((c, c), np.float64)
    log_q = np.empty(count, np.float64)
    diff_i = np.empty(count, np.float64)
    b_tmp = b.copy()
    for sample in range(n):
        if not use[sample]:
            continue
        guard = -1.0
        if guarded:
            guard = POLYNOMIAL_CANCELLATION * scales[sample]
        constant = constants[sample]
        for i in range(bits):
            if not inside[i] and b[i]:
                constant += unaries[sample, i]
                for j in range(i + 1, bits):
                    if not inside[j] and b[j]:
                        constant += couplings[sample, i, j]
        for t in range(c):
            ci = core[t]
            acc = unaries[sample, ci]
            for j in range(bits):
                if not inside[j] and b[j]:
                    acc += couplings[sample, ci, j]
            unary[t] = acc
            for u in range(t + 1, c):
                val_c = couplings[sample, ci, core[u]]
                coupling[t, u] = val_c
                coupling[u, t] = val_c
        values = quadratic_values(constant, unary, coupling)
        for code in range(count):
            val = values[code]
            if guarded and val < guard:
                for t in range(c):
                    b_tmp[core[t]] = (code >> t) & 1
                val = _eval_positive(c0[sample], u_pos[sample], p_pos[sample], b_tmp)
            log_q[code] = math.log(max(val, _TINY))
        for t in range(c):
            b_tmp[core[t]] = b[core[t]]
        for i in range(bits):
            has_dep = unaries[sample, i] != 0.0
            if not has_dep:
                for j in range(bits):
                    if couplings[sample, i, j] != 0.0:
                        has_dep = True
                        break
            if not has_dep and guarded:
                if u_pos[sample, i, 0] != u_pos[sample, i, 1]:
                    has_dep = True
                else:
                    for j in range(bits):
                        if j == i:
                            continue
                        lo = i if i < j else j
                        hi = j if i < j else i
                        if (
                            p_pos[sample, lo, hi, 0] != p_pos[sample, lo, hi, 1]
                            or p_pos[sample, lo, hi, 1] != p_pos[sample, lo, hi, 2]
                        ):
                            has_dep = True
                            break
            if not has_dep:
                continue
            t_i = core_pos[i]
            if t_i >= 0:
                bit_mask = 1 << t_i
                for code in range(count):
                    if (code & bit_mask) == 0:
                        if abs(log_q[code | bit_mask] - log_q[code]) > sensitivity_tolerance:
                            sensitive[i, sample] = True
                            break
            else:
                sign_i = 1.0 - 2.0 * b[i]
                base_delta = unaries[sample, i]
                for j in range(bits):
                    if not inside[j] and j != i and b[j]:
                        base_delta += couplings[sample, i, j]
                diff_i[0] = sign_i * base_delta
                for t in range(c):
                    width = 1 << t
                    step = sign_i * couplings[sample, i, core[t]]
                    for code in range(width):
                        diff_i[width + code] = diff_i[code] + step
                for code in range(count):
                    val = values[code] + diff_i[code]
                    if guarded and val < guard:
                        for t in range(c):
                            b_tmp[core[t]] = (code >> t) & 1
                        b_tmp[i] = 1 - b_tmp[i]
                        val = _eval_positive(c0[sample], u_pos[sample], p_pos[sample], b_tmp)
                        b_tmp[i] = 1 - b_tmp[i]
                    if abs(math.log(max(val, _TINY)) - log_q[code]) > sensitivity_tolerance:
                        sensitive[i, sample] = True
                        break
                for t in range(c):
                    b_tmp[core[t]] = b[core[t]]
    return sensitive


@kernel(
    overloads=(
        (
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 4, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.boolean, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.int8, 1, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.boolean,
            types.float64,
        ),
    ),
    cache=True,
    nogil=True,
)
def _completion_sensitive_ball(
    unaries,
    couplings,
    c0,
    u_pos,
    p_pos,
    scales,
    use,
    b,
    core,
    flips,
    sizes,
    base,
    field,
    guarded,
    sensitivity_tolerance,
):
    """Exact per-(founder, sample) flip sensitivity across every configuration of a Hamming-ball support."""
    n, bits = unaries.shape
    c = len(core)
    count = len(sizes)
    sensitive = np.zeros((bits, n), np.bool_)
    core_pos = np.full(bits, -1, np.int64)
    core_sign = np.empty(c, np.float64)
    for t in range(c):
        ci = core[t]
        core_pos[ci] = t
        core_sign[t] = 1.0 - 2.0 * b[ci]
    s_field = np.empty(c, np.float64)
    s_coup = np.empty((c, c), np.float64)
    pair_val = np.empty((c, c), np.float64)
    raw_vals = np.empty(count, np.float64)
    log_q = np.empty(count, np.float64)
    sc_i = np.empty(c, np.float64)
    b_tmp = b.copy()
    for sample in range(n):
        if not use[sample]:
            continue
        reference = base[sample]
        guard = -1.0
        if guarded:
            guard = POLYNOMIAL_CANCELLATION * scales[sample]
        raw_vals[0] = reference
        log_q[0] = math.log(max(reference, _TINY))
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
                val = reference
            elif sz == 1:
                val = reference + s_field[flips[config, 0]]
            elif sz == 2:
                val = pair_val[flips[config, 0], flips[config, 1]]
            elif sz == 3:
                t0 = flips[config, 0]
                t1 = flips[config, 1]
                t2 = flips[config, 2]
                val = pair_val[t0, t1] + s_field[t2] + s_coup[t2, t0] + s_coup[t2, t1]
            else:
                val = pair_val[flips[config, 0], flips[config, 1]]
                for a in range(2, sz):
                    ta = flips[config, a]
                    val += s_field[ta]
                    for d in range(a):
                        val += s_coup[ta, flips[config, d]]
            raw_vals[config] = val
            if guarded and val < guard:
                for a in range(sz):
                    idx_f = core[flips[config, a]]
                    b_tmp[idx_f] = 1 - b_tmp[idx_f]
                val = _eval_positive(c0[sample], u_pos[sample], p_pos[sample], b_tmp)
                for a in range(sz):
                    idx_f = core[flips[config, a]]
                    b_tmp[idx_f] = 1 - b_tmp[idx_f]
            log_q[config] = math.log(max(val, _TINY))
        for i in range(bits):
            has_dep = unaries[sample, i] != 0.0
            if not has_dep:
                for j in range(bits):
                    if couplings[sample, i, j] != 0.0:
                        has_dep = True
                        break
            if not has_dep and guarded:
                if u_pos[sample, i, 0] != u_pos[sample, i, 1]:
                    has_dep = True
                else:
                    for j in range(bits):
                        if j == i:
                            continue
                        lo = i if i < j else j
                        hi = j if i < j else i
                        if (
                            p_pos[sample, lo, hi, 0] != p_pos[sample, lo, hi, 1]
                            or p_pos[sample, lo, hi, 1] != p_pos[sample, lo, hi, 2]
                        ):
                            has_dep = True
                            break
            if not has_dep:
                continue
            sign_i = 1.0 - 2.0 * b[i]
            fi_base = field[sample, i]
            t_i = core_pos[i]
            for t in range(c):
                sc_i[t] = core_sign[t] * couplings[sample, i, core[t]]
            for config in range(count):
                sz = sizes[config]
                s_cur = sign_i
                delta_f = fi_base
                for a in range(sz):
                    ta = flips[config, a]
                    if ta == t_i:
                        s_cur = -sign_i
                    else:
                        delta_f += sc_i[ta]
                val = raw_vals[config] + s_cur * delta_f
                if guarded and val < guard:
                    for a in range(sz):
                        idx_f = core[flips[config, a]]
                        b_tmp[idx_f] = 1 - b_tmp[idx_f]
                    b_tmp[i] = 1 - b_tmp[i]
                    val = _eval_positive(c0[sample], u_pos[sample], p_pos[sample], b_tmp)
                    b_tmp[i] = 1 - b_tmp[i]
                    for a in range(sz):
                        idx_f = core[flips[config, a]]
                        b_tmp[idx_f] = 1 - b_tmp[idx_f]
                if abs(math.log(max(val, _TINY)) - log_q[config]) > sensitivity_tolerance:
                    sensitive[i, sample] = True
                    break
    return sensitive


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
    somewhere in the enumerated support (core cube or Hamming ball).
    """
    constants, unaries, couplings = completion_quadratics(evidence, use, weights, pairs, fixed, unknown)
    bits = len(unknown)
    # True per-unknown-founder carrier mass: sum over used samples of P(sample carries founder),
    # matching _carrier_support in site_release_marginals (unordered weights already sum both
    # ordered het slots, so a homozygote counts once and a heterozygote adds mass to each founder).
    bit_index = unknown_bit_index(len(fixed), unknown)
    carrier_mass = np.zeros(bits, np.float64)
    n = len(evidence)
    n_pairs = len(pairs)
    for sample in range(n):
        if not use[sample]:
            continue
        for state in range(n_pairs):
            mass = weights[sample, state]
            if mass == 0.0:
                continue
            first = pairs[state, 0]
            second = pairs[state, 1]
            a = bit_index[first]
            if a >= 0:
                carrier_mass[a] += mass
            if second != first:
                b_idx = bit_index[second]
                if b_idx >= 0:
                    carrier_mass[b_idx] += mass
    guarded = _completion_needs_guard(evidence, use)
    if guarded:
        c0, u_pos, p_pos, scales = _completion_positive_terms(evidence, use, weights, pairs, fixed, unknown)
        b, core, _, flips, sizes, log_likelihood, _, base, field, info, _, _ = _compact_core_support_guarded(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, prior, carrier_mass, settings, np.bool_(False)
        )
    else:
        c0 = np.empty(0, np.float64)
        u_pos = np.empty((0, 0, 0), np.float64)
        p_pos = np.empty((0, 0, 0, 0), np.float64)
        scales = np.empty(0, np.float64)
        b, core, _, flips, sizes, log_likelihood, _, base, field, info, _, _ = _compact_core_support(
            constants, unaries, couplings, use, prior, carrier_mass, settings, np.bool_(False)
        )
    if sensitivity_tolerance >= 0.0:
        if info[INFO_METHOD] == METHOD_CORE_BALL:
            sensitive = _completion_sensitive_ball(
                unaries,
                couplings,
                c0,
                u_pos,
                p_pos,
                scales,
                use,
                b,
                core,
                flips,
                sizes,
                base,
                field,
                guarded,
                sensitivity_tolerance,
            )
        else:
            sensitive = _completion_sensitive_cube(
                constants,
                unaries,
                couplings,
                c0,
                u_pos,
                p_pos,
                scales,
                use,
                b,
                core,
                guarded,
                sensitivity_tolerance,
            )
    else:
        sensitive = np.zeros((bits, n), np.bool_)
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
