"""Exact parent inclusion for one controlled transmitted region."""

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._arrays import real_array

_TINY = np.finfo(np.float64).tiny


@dataclass(frozen=True)
class ParentSupport:
    """Unconditional posterior probabilities. The last three arrays follow candidate order."""

    count_probability: NDArray[np.float64]
    single_probability: NDArray[np.float64]
    presence_probability: NDArray[np.float64]
    pair_probability: NDArray[np.float64]


def _log_distribution(weights):
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.all(weights.any(axis=-1)):
        raise ValueError("each distribution needs finite nonnegative weights with positive total")
    with np.errstate(divide="ignore"):
        logs = np.log(weights)
    return logs - np.logaddexp.reduce(logs, axis=-1, keepdims=True)


def _donor(weights, logs):
    """Normalize a positive-sum row without losing vanishing transmissions."""
    peak = float(max(weights))
    total = 0.0
    for x in weights:
        total += float(x) / peak
    normalizer = math.log(total)
    for s in range(len(weights)):
        x = float(weights[s])
        if x == 0:
            logs[s] = -math.inf
        else:
            # The normalized probability may underflow even though both
            # factors are representable. Keep its logarithm in that case.
            ratio = x / peak
            relative = math.log(ratio) if ratio >= _TINY else math.log(x) - math.log(peak)
            logs[s] = relative - normalizer


def _column(donors, s, summary):
    """Log sum of a column and the smaller sum excluding one maximum."""
    largest = runner_up = -math.inf
    owner = 0
    for i in range(len(donors)):
        x = donors[i, s]
        if x > largest:
            runner_up, largest, owner = largest, x, i
        elif x > runner_up:
            runner_up = x
    others = -math.inf
    if runner_up != -math.inf:
        total = 0.0
        for i in range(len(donors)):
            if i != owner:
                total += math.exp(donors[i, s] - runner_up)
        others = runner_up + math.log(total)
    summary[s, 0] = largest
    summary[s, 1] = others
    summary[s, 2] = np.logaddexp(largest, others)


def _sum_logs(values):
    """Reduce relative to the largest attainable term, preserving structural zeros."""
    peak = max(values)
    if peak == -math.inf:
        return peak
    mass = 0.0
    for value in values:
        mass += math.exp(value - peak)
    return peak + math.log(mass)


def _contract(first, stop, donors, summary, evidence, missing, anchor, out):
    """Use a single stream of state messages for all three named events."""
    k = len(missing)
    active = np.empty(k, dtype=np.intp)
    terms = np.empty((3, k))
    for i in range(first, stop):
        row = donors[i]
        width = 0
        for s in range(k):
            if row[s] != -math.inf:
                active[width] = s
                width += 1
        for s in range(k):
            # Conditional on state s of the other contributor, marginalize
            # this donor's states before adding any identity or count prior.
            peak = -math.inf
            for p in range(width):
                t = active[p]
                peak = max(peak, row[t] + evidence[s, t])
            if peak == -math.inf:
                terms[0, s] = terms[1, s] = terms[2, s] = -math.inf
                continue
            message = peak
            if width > 1:
                mass = 0.0
                for p in range(width):
                    t = active[p]
                    mass += math.exp(row[t] + evidence[s, t] - peak)
                message += math.log(mass)
            # A largest contributor (including a tied largest) has its
            # complement explicitly. Any other share is at most one half.
            if row[s] == summary[s, 0]:
                other = summary[s, 1]
            else:
                full = summary[s, 2]
                other = full + math.log1p(-math.exp(row[s] - full))
            terms[0, s] = message + missing[s]
            terms[1, s] = message + other
            terms[2, s] = message + donors[anchor, s]
        out[0, i] = _sum_logs(terms[0])
        out[1, i] = _sum_logs(terms[1])
        out[2, i] = -math.inf if i == anchor else _sum_logs(terms[2])


def _serial(x, donors, summary, evidence, missing, anchor, out, team):
    for i in range(len(donors)):
        _donor(x[i], donors[i])
    for s in range(len(missing)):
        _column(donors, s, summary)
    _contract(0, len(donors), donors, summary, evidence, missing, anchor, out)


@cache
def _kernels():
    from numba import njit
    from numba.extending import register_jitable

    for function in (_donor, _column, _sum_logs, _contract):
        register_jitable(function)

    @njit(cache=True, nogil=True)
    def worker(x, donors, summary, evidence, missing, anchor, out, code):
        m = len(donors)
        k = len(missing)
        if code >= 0:
            for i in range(m):
                _donor(x[i], donors[i])
            for s in range(k):
                _column(donors, s, summary)
            _contract(0, m, donors, summary, evidence, missing, anchor, out)
            return
        packed = -code - 1
        phase = packed & 3
        rest = packed >> 2
        width = rest & 0x3FFFFFFF
        lane = rest >> 30
        if phase == 0:
            first, stop = lane * m // width, (lane + 1) * m // width
            for i in range(first, stop):
                _donor(x[i], donors[i])
        elif phase == 1:
            first, stop = lane * k // width, (lane + 1) * k // width
            for s in range(first, stop):
                _column(donors, s, summary)
        else:
            first, stop = lane * m // width, (lane + 1) * m // width
            _contract(first, stop, donors, summary, evidence, missing, anchor, out)

    return njit(cache=True, nogil=True)(_serial), worker


def _messages(x, evidence, missing, anchor, team):
    m, k = x.shape
    donors = np.empty_like(x)
    summary = np.empty((k, 3))
    out = np.empty((3, m))
    x = x.view()
    x.flags.writeable = False
    team = min(team, m)
    args = x, donors, summary, evidence, missing, anchor, out, team
    # Use the same equations directly for the bounded four-donor example.
    if m * k * k <= 64:
        _serial(*args)
    elif team == 1:
        _kernels()[0](*args)
    else:
        from concurrent.futures import ThreadPoolExecutor

        worker = _kernels()[1]

        def code(phase, lane, width):
            return -((((lane << 30) | width) << 2) | phase) - 1

        def run_phase(pool, phase, width):
            if width <= 1:
                worker(x, donors, summary, evidence, missing, anchor, out, code(phase, 0, 1))
                return
            if not worker.signatures:
                worker(x, donors, summary, evidence, missing, anchor, out, code(phase, 0, width))
                futures = [
                    pool.submit(worker, x, donors, summary, evidence, missing, anchor, out,
                                code(phase, lane, width))
                    for lane in range(1, width)
                ]
            else:
                futures = [
                    pool.submit(worker, x, donors, summary, evidence, missing, anchor, out,
                                code(phase, lane, width))
                    for lane in range(1, width)
                ]
                worker(x, donors, summary, evidence, missing, anchor, out, code(phase, 0, width))
            for future in futures:
                future.result()

        with ThreadPoolExecutor(max_workers=team - 1) as pool:
            run_phase(pool, 0, team)
            run_phase(pool, 1, min(team, k))
            run_phase(pool, 2, team)
    return out


def _center_evidence(evidence, x, f, prior):
    """Scale by an attainable state so excluded self pairs cannot drown out the prior."""
    carriers = x > 0
    count = carriers.sum(axis=0)
    sampled, absent = count > 0, f > 0
    possible = (prior[0] > 0) & np.outer(absent, absent)
    if prior[1] > 0:
        mixed = np.outer(sampled, absent)
        possible |= mixed | mixed.T
    if prior[2] > 0:
        # Nonempty carrier sets admit distinct donors unless both are
        # singletons containing the same individual.
        first = carriers.argmax(axis=0)
        sole = count == 1
        self_only = np.outer(sole, sole) & (first[:, None] == first)
        possible |= np.outer(sampled, sampled) & ~self_only
    # Compute differences before rounding to float64. Python integer
    # subtraction also avoids wraparound for unsigned offsets.
    supported = evidence[possible]
    maximum = supported.max()
    if maximum == -np.inf:
        raise ValueError("evidence is impossible under the supplied prior")
    centered = np.full(possible.shape, -np.inf)
    with np.errstate(over="ignore"):
        delta = supported - maximum
        if delta.dtype.kind == "O":
            # The difference of two finite log weights may exceed the
            # negative float64 range. Its relative mass rounds to zero.
            delta[delta < -float(np.finfo(float).max)] = -math.inf
        centered[possible] = delta
    return centered


def _log_evidence(values):
    """Validate the float64 range but keep extra precision until centering."""
    checked = real_array(values, "log likelihoods")
    # A Python integer mixed with -inf can lose a full nat even during
    # dtype inference. Keep the individual numbers for such containers.
    raw = np.asarray(values, dtype=None if isinstance(values, np.ndarray) else object)
    if raw.dtype.kind == "O":
        # Mixed integer and floating-point subtraction can itself erase a
        # unit contrast. Use exact ratios only when float64 loses input bits.
        values = [v.item() if isinstance(v, np.generic) else v for v in raw.flat]
        if all(v == float(v) for v in values):
            raw = checked
        else:
            exact = [Fraction(v) if v != -math.inf else -math.inf for v in values]
            raw = np.array(exact, dtype=object).reshape(raw.shape)
    elif raw.dtype.kind in "iu" and raw.dtype.itemsize >= 8:
        raw = raw.astype(object)
    elif raw.dtype.itemsize <= 8:
        raw = checked
    if not np.array_equal(raw, raw.T) or np.any(np.isposinf(checked)):
        raise ValueError("supply symmetric log likelihoods, finite or -inf")
    if np.all(np.isneginf(checked)):
        raise ValueError("all transmitted states are impossible")
    return raw


def parent_support(
    log_likelihood: ArrayLike,
    gametes: ArrayLike,
    population: ArrayLike,
    count_prior: ArrayLike,
    anchor: int,
    *, threads: int = 1,
) -> ParentSupport:
    """Compare zero, one or two sampled parents for one focal child.

    Supply a symmetric [K,K] natural log likelihood of the child's observation
    conditional on the two transmitted states. Use -inf for impossible states.
    Rows of gametes [M,K] describe all M other samples, excluding this child.
    Supply predictive laws obtained without using the child's observation.
    Given the identities and these laws the two transmissions are independent.
    Correlated uncertainty about the donors requires a joint model instead.
    A missing parent draws from population [K]. The prior over
    counts [3] chooses distinct sampled parents uniformly given the count.
    Supply distributions as nonnegative relative weights. Require M >= 2.

    Return fresh arrays for the count, the sole sampled parent, each name
    regardless of count, and each unordered pair containing the requested
    zero-based anchor. Only the count array necessarily sums to one. No
    inferred direction, family independence or calibration is asserted.
    Invalid inputs and impossible conditioning raise ValueError. Inputs are
    read only. threads limits parallel candidates and defaults to one.
    Work O(M K²), scratch O(M K + K²), output O(M).
    """
    try:
        evidence = _log_evidence(log_likelihood)
        x = real_array(gametes, "gamete weights")
        f = real_array(population, "population weights")
        prior = real_array(count_prior, "count prior")
        threads = index(threads)
        anchor = index(anchor)
    except (TypeError, OverflowError) as exc:
        raise ValueError("expected numeric arrays, integer anchor and integer threads") from exc
    if threads < 1:
        raise ValueError("threads must be positive")
    if x.ndim != 2 or len(x) < 2 or x.shape[1] == 0:
        raise ValueError("supply gamete weights for at least two candidates")
    m, k = x.shape
    if evidence.shape != (k, k) or f.shape != (k,) or prior.shape != (3,) or not 0 <= anchor < m:
        raise ValueError("check state and count dimensions and the candidate index")
    if not (x.min() >= 0 and x.max() < math.inf and x.any(axis=1).all()):
        raise ValueError("each donor needs finite nonnegative weights with positive total")
    missing, counts = map(_log_distribution, (f, prior))
    if evidence.min() == evidence.max():
        # A missing observation gives every identity set the same factor.
        # Use the exact symmetry so no name is favored by rounding noise.
        single = np.full(m, math.exp(counts[1] - math.log(m)))
        present = np.full(m, math.exp(np.logaddexp(counts[1], counts[2] + math.log(2)) - math.log(m)))
        pairs = np.full(m, math.exp(counts[2] - math.log(math.comb(m, 2))))
        pairs[anchor] = 0.0
        return ParentSupport(np.exp(counts), single, present, pairs)
    evidence = _center_evidence(evidence, x, f, prior)
    single, incident, anchored = _messages(x, evidence, missing, anchor, min(m, threads))
    zero = counts[0] + np.logaddexp.reduce(missing[:, None] + evidence + missing, axis=None)
    single += counts[1] - math.log(m)
    pair_prior = counts[2] - math.log(math.comb(m, 2))
    incident += pair_prior
    anchored += pair_prior

    # Each unordered pair is incident to exactly two candidate names.
    by_count = np.array([zero, np.logaddexp.reduce(single), np.logaddexp.reduce(incident) - math.log(2)])
    normalizer = np.logaddexp.reduce(by_count)
    if normalizer == -np.inf:
        raise ValueError("evidence is impossible under the supplied prior")
    return ParentSupport(
        np.exp(by_count - normalizer),
        np.exp(single - normalizer),
        np.exp(np.logaddexp(single, incident) - normalizer),
        np.exp(anchored - normalizer),
    )
