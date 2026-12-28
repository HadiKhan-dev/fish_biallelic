"""One donor, independent meioses, one shared uncertain panel. See docs/haploom.md."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from operator import index

from .panels import panel_support


@dataclass(frozen=True)
class Transmission:
    """Panel support and endpoint changes in input order. None denotes impossible conditioning."""

    panel_probability: tuple[float, ...]
    panel_log_likelihood: tuple[float | None, ...]
    conditional_change: tuple[tuple[float | None, ...], ...]
    change_probability: tuple[float, ...]


def _log(x: float) -> float:
    return math.log(x) if x else -math.inf


def _log_sum(a: float, b: float) -> float:
    """Log of the sum of two masses, including genuine zeros on map plateaus."""
    if b > a:
        a, b = b, a
    return a if b == -math.inf else a + math.log1p(math.exp(b - a))


def _add(total, low, value):
    """TwoSum on finite terms. Retain what the rounded sum discarded."""
    updated = total + value
    change = updated - total
    return updated, low + ((total - (updated - change)) + (value - change))


def _factor(total, low, exponent, value):
    """Accumulate a product as an integer power of two and a bounded log per factor."""
    if value == 0 or total == -math.inf:
        return -math.inf, 0.0, 0
    # Summing log(x) directly can lose an entire panel contrast when
    # compensating factors have very different magnitudes. frexp is exact.
    m, e = math.frexp(value)
    total, low = _add(total, low, math.log(2 * m))
    return total, low, exponent + (e - 1)


def _meiosis(panel, intervals, observations):
    """Joint start/current masses. Each positive gap advances the chain once."""
    first, second = panel
    aa = bb = -math.log(2)
    ab = ba = -math.inf
    scale = residual = 0.0
    exponent = 0
    site = 0
    while True:
        # No transition is possible on a plateau. Sum each copy's emission
        # logs before applying incoming odds. Even a very rare path can be
        # the only survivor at the far end, after thousands of penalties.
        left = right = lerr = rerr = 0.0
        le = re = 0
        while True:
            pair = observations[site]
            left, lerr, le = _factor(left, lerr, le, float(pair[first[site]]))
            right, rerr, re = _factor(right, rerr, re, float(pair[second[site]]))
            if site == len(intervals) or intervals[site] > 0:
                break
            site += 1
        if left == right == -math.inf:
            return -math.inf, 0.0, 0.0, 0.0
        contrast = ((left - right) + (le - re) * math.log(2)) + (lerr - rerr)
        if contrast >= 0:
            scale, residual = _add(scale, residual + lerr, left)
            exponent += le
            left, right = 0.0, -contrast
        else:
            scale, residual = _add(scale, residual + rerr, right)
            exponent += re
            left, right = contrast, 0.0
        aa, ab, ba, bb = aa + left, ab + right, ba + left, bb + right
        if site == len(intervals):
            break

        peak = max(aa, ab, ba, bb)
        scale, residual = _add(scale, residual, peak)
        aa, ab, ba, bb = aa - peak, ab - peak, ba - peak, bb - peak
        switch = -0.5 * math.expm1(-2.0 * intervals[site])
        stay, flip = math.log1p(-switch), _log(switch)
        aa, ab = _log_sum(aa + stay, ab + flip), _log_sum(ab + stay, aa + flip)
        ba, bb = _log_sum(ba + stay, bb + flip), _log_sum(bb + stay, ba + flip)
        site += 1

    changed = _log_sum(ab, ba)
    total = _log_sum(_log_sum(aa, bb), changed)
    scale, residual = _add(scale, residual, total)
    # One homogeneous output row. Integer powers fit exactly in binary64
    # through more than eight trillion markers per gamete.
    return scale, residual, float(exponent), math.exp(changed - total)


def _valid_gamete(observations):
    # Validate both alleles even for impossible chains or unused alleles.
    for site in range(len(observations)):
        if not (0 <= observations[site, 0] < math.inf and 0 <= observations[site, 1] < math.inf):
            return False
    return True


@cache
def _kernels():
    """Compile the long-chain recurrence lazily, with one or several workers."""
    from numba import njit
    from numba.extending import register_jitable

    for function in (_log, _log_sum, _add, _factor, _meiosis, _valid_gamete):
        register_jitable(function)

    @njit(cache=True, nogil=True)
    def serial(panels, gaps, evidence, out):
        for g in range(len(evidence)):
            if not _valid_gamete(evidence[g]):
                return False
        for h in range(len(panels)):
            for g in range(len(evidence)):
                out[h, g, :] = _meiosis(panels[h], gaps, evidence[g])
        return True

    @njit(cache=True, nogil=True)
    def threaded(panels, gaps, evidence, out):
        for g in range(len(evidence)):
            if not _valid_gamete(evidence[g]):
                return False
        for h in range(len(panels)):
            for g in range(len(evidence)):
                out[h, g, :] = _meiosis(panels[h], gaps, evidence[g])
        return True

    return serial, threaded


def _array_terms(panels, intervals, likelihoods, threads):
    import numpy as np

    from ._arrays import check_entries

    check_entries((panels, intervals, likelihoods), allow_flags=True)
    rows, gaps, data = map(np.asarray, (panels, intervals, likelihoods))
    sites = len(gaps) + 1
    if rows.ndim != 3 or rows.shape[1:] != (2, sites) or rows.dtype.kind not in "iub":
        raise ValueError("each panel needs two integer rows with one allele per site")
    if not np.all((rows == 0) | (rows == 1)):
        raise ValueError("panel alleles must be 0 or 1")
    if data.ndim != 3 or data.shape[1:] != (sites, 2) or not len(data) or data.dtype.kind not in "iufb":
        raise ValueError("each gamete needs two allele likelihoods per site")
    if gaps.ndim != 1 or gaps.dtype.kind not in "iufb":
        raise ValueError("expected one numeric interval per gap")
    # One signature for sliced, read-only and ordinary dense arrays.
    rows = np.require(rows, np.int8, ["C", "A", "W"])

    def binary64(values):
        with np.errstate(under="ignore", over="ignore"):
            converted = np.require(values, np.float64, ["C", "A", "W"])
        if values.dtype.itemsize > 8 and np.any((values != 0) & (converted == 0)):
            raise ValueError("nonzero distance or likelihood below binary64 range")
        return converted

    gaps, data = binary64(gaps), binary64(data)
    if np.any(gaps < 0) or not np.isfinite(gaps).all():
        raise ValueError("intervals_morgans must be finite and nonnegative")

    serial, threaded = _kernels()
    h_count, g_count = len(rows), len(data)
    out = np.empty((h_count, g_count, 4))
    team = min(threads, h_count * g_count)
    if team <= 1:
        valid = serial(rows, gaps, data, out)
    else:
        from concurrent.futures import ThreadPoolExecutor

        if g_count >= team:
            def chunk(lane):
                g0, g1 = lane * g_count // team, (lane + 1) * g_count // team
                for h in range(h_count):
                    if not threaded(rows[h:h + 1], gaps, data[g0:g1], out[h:h + 1, g0:g1, :]):
                        return False
                return True
        elif h_count >= team:
            def chunk(lane):
                h0, h1 = lane * h_count // team, (lane + 1) * h_count // team
                return bool(threaded(rows[h0:h1], gaps, data, out[h0:h1]))
        else:
            total = h_count * g_count

            def chunk(lane):
                t0, t1 = lane * total // team, (lane + 1) * total // team
                for task in range(t0, t1):
                    h, g = divmod(task, g_count)
                    if not threaded(rows[h:h + 1], gaps, data[g:g + 1], out[h:h + 1, g:g + 1, :]):
                        return False
                return True

        if not threaded.signatures:
            valid = chunk(0)
            with ThreadPoolExecutor(max_workers=team - 1) as pool:
                futures = [pool.submit(chunk, lane) for lane in range(1, team)]
                for future in futures:
                    valid = future.result() and valid
        else:
            with ThreadPoolExecutor(max_workers=team - 1) as pool:
                futures = [pool.submit(chunk, lane) for lane in range(1, team)]
                valid = chunk(0)
                for future in futures:
                    valid = future.result() and valid
    if not valid:
        raise ValueError("likelihoods must be finite and nonnegative")
    return out


def _tiny_terms(panels, intervals, likelihoods):
    """Direct log recursion for at most 16 total site visits, including all gametes.

    Here even the most extreme finite log factors have a small total scale.
    Avoid array setup and the long-chain compensation. Precompute each
    emission and transition once for all competing chains.
    """
    transitions = []
    for d in intervals:
        if d < 0 or not math.isfinite(d) or (d and not float(d)):
            raise ValueError("expected finite nonnegative binary64 intervals")
        switch = -0.5 * math.expm1(-2.0 * float(d))
        transitions.append((math.log1p(-switch), _log(switch)))

    sites = len(intervals) + 1
    observations = []
    for gamete in likelihoods:
        if len(gamete) != sites:
            raise ValueError("expected one likelihood pair per site")
        logs = []
        for x, y in gamete:
            if x < 0 or y < 0 or not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("likelihoods must be finite and nonnegative")
            if (x and not float(x)) or (y and not float(y)):
                raise ValueError("nonzero likelihood below binary64 range")
            logs.append((_log(x), _log(y)))
        observations.append(logs)
    if not observations:
        raise ValueError("at least one gamete is required")

    for first, second in panels:
        # NumPy boolean scalars do not implement Python's index protocol.
        if hasattr(first, "tolist"):
            first = first.tolist()
        if hasattr(second, "tolist"):
            second = second.tolist()
        if len(first) != sites or len(second) != sites:
            raise ValueError("each panel needs two homologues with one allele per site")
        for row in (first, second):
            for x in row:
                if index(x) not in (0, 1):
                    raise ValueError("panel alleles must be 0 or 1")
        terms = []
        for logs in observations:
            aa, bb = logs[0][first[0]], logs[0][second[0]]
            ab = ba = -math.inf
            for j, (stay, flip) in enumerate(transitions, 1):
                left, right = logs[j][first[j]], logs[j][second[j]]
                aa, ab = _log_sum(aa + stay, ab + flip) + left, _log_sum(ab + stay, aa + flip) + right
                ba, bb = _log_sum(ba + stay, bb + flip) + left, _log_sum(bb + stay, ba + flip) + right
            change = _log_sum(ab, ba)
            total = _log_sum(_log_sum(aa, bb), change)
            terms.append((total - math.log(2), 0.0 if total == -math.inf else math.exp(change - total)))
        yield terms


def _joint(terms):
    """Reduce the binary exponents exactly before rounding the joint log score."""
    scores, errors, powers, changes = terms.T.tolist()
    # Multiplication by log(2) per gamete would round away small prior odds
    # when very large exponents cancel. Split the exact dyadic product of
    # the integer sum and binary64 log(2) into its whole and fractional parts.
    numerator, denominator = math.log(2).as_integer_ratio()
    whole, rest = divmod(sum(map(int, powers)) * numerator, denominator)
    parts = scores + errors + [whole, rest / denominator]
    total = math.fsum(parts)
    low = math.fsum((*parts, -total)) if math.isfinite(total) else 0.0
    return total, low, tuple(changes)


def transmission(
    panels: Sequence[Sequence[Sequence[int]]],
    intervals_morgans: Sequence[float],
    likelihoods: Sequence[Sequence[Sequence[float]]],
    prior: Sequence[float],
    *, threads: int = 1,
) -> Transmission:
    """Compare specified two-copy panels shared by all observed gametes.

    Supply binary panels [panel, copy, site], distances in Morgans [gap],
    relative evidence [gamete, site, allele] and relative prior masses [panel].
    (1, 1) is neutral. Sites are conditionally independent given the transmitted
    alleles. A change is a different copy at the two endpoints. Inputs are read
    only. Invalid inputs or observations with zero marginal mass raise ValueError.
    threads bounds the team for independent panel-gamete chains. It defaults
    to one so concurrent callers can share the available CPUs explicitly.
    """
    log_likelihoods, residuals, conditional = [], [], []
    try:
        threads = index(threads)
        if threads < 1:
            raise ValueError("threads must be positive")
        gametes = len(likelihoods)
        work = len(panels) * gametes * (len(intervals_morgans) + 1)
        # Warm setup dominated on small lists through about 16 site visits.
        # Keep the same numerical route at any thread grant.
        tiny = work <= 16
        terms = (_tiny_terms(panels, intervals_morgans, likelihoods) if tiny
                 else _array_terms(panels, intervals_morgans, likelihoods, threads))
        for panel_terms in terms:
            if tiny:
                scores, changes = zip(*panel_terms, strict=True)
                total, low = math.fsum(scores), 0.0
            else:
                total, low, changes = _joint(panel_terms)
            log_likelihoods.append(total)
            residuals.append(low)
            conditional.append((None,) * gametes if total == -math.inf else changes)
    except (TypeError, OverflowError) as exc:
        raise ValueError("expected numeric arrays with the documented axes") from exc

    try:
        support = panel_support(log_likelihoods, prior, residuals)
    except (TypeError, OverflowError) as exc:
        raise ValueError("expected numeric prior masses") from exc
    probability = support.panel_probability
    marginal = conditional[0] if len(conditional) == 1 else tuple(
        math.fsum(p * row[g] for p, row in zip(probability, conditional, strict=True) if p)
        for g in range(len(likelihoods))
    )
    return Transmission(probability, support.panel_log_likelihood, tuple(conditional), marginal)
