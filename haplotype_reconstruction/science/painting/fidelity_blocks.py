"""Symmetric scalar-chain E-step for fully anchored founder panels.

Track order inside the kernel is K faithful named, K error named, BACKGROUND.
A row x propagates to the two states of founder i by

    stay_i x_i F + move_i (sum(x) - sum(x_i)) pi

where F is the two-state fidelity transition and pi its stationary law.
Two row transforms, transposing between them, propagate the pair law. Its
adjoint splits the expected transitions into the same sufficient statistics
as the general chain. Exchangeable homologues give twice the one-track
counts. Every label and pair remains in the calculation.

The alternate ordering is internal. No state array crosses the boundary.
The fit owns a bounded cache of scaled emissions for its fixed batch sequence.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel, ro_view

# A one-track probability of at least exp(-65) bounds the odds that the two
# observations on either side of a bin can contribute by exp(4 * 65). With
# the wider exponent origin, even a likelihood gap of 1,250 nats remains
# representable before normalization. A discarded exponent has posterior
# below exp(-990). The largest amplitude times 61**2 stays below exp(521).
_PROBABILITY_FLOOR = math.exp(-65.0)
_WIDE_RANGE = 500.0
_SHIFT = 512.0
# A reciprocal of a smaller mass is too close to the floating range limit.
_MIN_MASS = 1.0e-290


def safe_geometry(transition, fidelity, share, destination):
    """Verify the lower bound for every start, reset, self-transition and flip."""
    stationary = min(share, 1.0 - share)
    if not stationary * np.min(destination) >= _PROBABILITY_FLOOR:
        return False
    if not len(transition):
        return True
    return (
        stationary * np.min(transition[:, 1]) >= _PROBABILITY_FLOOR
        and np.min(transition[:, 0]) * np.min(fidelity) >= _PROBABILITY_FLOOR
    )


@kernel(overloads="f64[3]:ro, i64", cache=True, parallel=True, nogil=True)
def _prepare(raw, labels):
    """Retain every finite symmetric emission, using a common log scale per bin."""
    samples, _, bins = raw.shape
    factors = np.empty((samples, bins, labels, labels))
    gauge = np.empty(samples)
    safe = np.empty(samples, np.bool_)
    for sample in prange(samples):
        scale = 0.0
        valid = True
        for b in range(bins):
            high = -np.inf
            low = np.inf
            for i in range(labels):
                for j in range(i + 1):
                    value = raw[sample, i * labels + j, b]
                    if not math.isfinite(value) or value != raw[sample, j * labels + i, b]:
                        valid = False
                    high = max(high, value)
                    low = min(low, value)
            shift = _SHIFT if high - low > _WIDE_RANGE else 0.0
            scale += high - shift
            for i in range(labels):
                for j in range(i + 1):
                    amp = math.exp((raw[sample, i * labels + j, b] - high) + shift)
                    factors[sample, b, i, j] = amp
                    factors[sample, b, j, i] = amp
        gauge[sample] = scale
        safe[sample] = valid and math.isfinite(scale)
    return factors, gauge, safe


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _forward_step(source, tmp, target, k, fac, transition, fid, prior, err):
    n = 2 * k + 1
    z = 2 * k
    s = transition[0, 0]
    f00, f01, f10, f11 = s * fid[0, 0], s * fid[0, 1], s * fid[1, 0], s * fid[1, 1]
    ff, fe = prior * transition[1, 0], err * transition[1, 0]
    sb, mb = transition[0, k], transition[1, k]
    # First pass. Put second homologue in the leading dimension.
    for i in range(n):
        total = 0.0
        for j in range(n):
            total += source[i, j]
        for j in range(k):
            a, d = source[i, j], source[i, j + k]
            rest = max(0.0, total - (a + d))
            tmp[j, i] = a * f00 + d * f10 + rest * ff
            tmp[j + k, i] = a * f01 + d * f11 + rest * fe
        v = source[i, z]
        tmp[z, i] = sb * v + mb * max(0.0, total - v)
    # Second pass and emission. Only the first K tracks have individual evidence.
    norm = 0.0
    for i in range(n):
        total = 0.0
        for j in range(n):
            total += tmp[i, j]
        ii = min(k, i)
        bg = fac[ii, k]
        for j in range(k):
            a, d = tmp[i, j], tmp[i, j + k]
            rest = max(0.0, total - (a + d))
            v = (a * f00 + d * f10 + rest * ff) * fac[ii, j]
            w = (a * f01 + d * f11 + rest * fe) * bg
            target[i, j] = v
            target[i, j + k] = w
            norm += v + w
        a = tmp[i, z]
        v = (sb * a + mb * max(0.0, total - a)) * bg
        target[i, z] = v
        norm += v
    return norm


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _adjoint(source, tmp, out, alpha, k, fac, transition, fid, prior, err):
    """B = T (source * fac) T^t, then split each alpha * B into its eight joint edge events."""
    n, z = 2 * k + 1, 2 * k
    s = transition[0, 0]
    f00, f01, f10, f11 = s * fid[0, 0], s * fid[0, 1], s * fid[1, 0], s * fid[1, 1]
    ff, fe = prior * transition[1, 0], err * transition[1, 0]
    sb, mb = transition[0, k], transition[1, k]
    for i in range(n):
        ii = min(k, i)
        bg = fac[ii, k]
        mf, me = 0.0, 0.0
        for j in range(k):
            a = source[i, j] * fac[ii, j]
            d = source[i, j + k] * bg
            source[i, j] = a
            source[i, j + k] = d
            mf += a
            me += d
        v = source[i, z] * bg
        mbg = mb * v
        for j in range(k):
            a, d = source[i, j], source[i, j + k]
            off = max(0.0, mf - a) * ff + max(0.0, me - d) * fe + mbg
            tmp[j, i] = f00 * a + f01 * d + off
            tmp[j + k, i] = f10 * a + f11 * d + off
        tmp[z, i] = sb * v + mf * ff + me * fe
    moves = enterf = entere = starts = ends = stayf = staye = staybg = bg_count = scale = 0.0
    for i in range(n):
        mf, me = 0.0, 0.0
        for j in range(k):
            mf += tmp[i, j]
            me += tmp[i, j + k]
        v = tmp[i, z]
        mbg = mb * v
        for j in range(k):
            a, d = tmp[i, j], tmp[i, j + k]
            newf, newe = max(0.0, mf - a) * ff, max(0.0, me - d) * fe
            changed = newf + newe + mbg
            keep0, flip0 = f00 * a, f01 * d
            keep1, flip1 = f11 * d, f10 * a
            v0 = keep0 + flip0 + changed
            v1 = keep1 + flip1 + changed
            out[i, j] = v0
            out[i, j + k] = v1
            scale += v0 + v1
            af, ae = alpha[i, j], alpha[i, j + k]
            moves += (af + ae) * changed
            enterf += (af + ae) * newf
            entere += (af + ae) * newe
            starts += af * flip0
            ends += ae * flip1
            stayf += af * keep0
            staye += ae * keep1
        af = alpha[i, z]
        newf, newe = mf * ff, me * fe
        keep = sb * v
        value = keep + newf + newe
        out[i, z] = value
        scale += value
        moves += af * (newf + newe)
        enterf += af * newf
        entere += af * newe
        staybg += af * keep
        bg_count += af * value
    total = moves + starts + ends + stayf + staye + staybg
    return scale, total, moves, starts, ends, stayf, staye, entere, enterf, staybg, bg_count


@kernel(overloads=(), cache=True, nogil=True)
def _sample(fac, gauge, tr, fid, share, dest, edge, initial, bg):
    # Forward recursion and adjoint each depend on the previous bin in that direction.
    k = len(dest) - 1
    n = 2 * k + 1
    nb = len(fac)
    a = np.empty((nb, n, n))
    tmp = np.empty((n, n))
    bwd = np.ones((n, n))
    new = np.empty((n, n))
    prior = 1.0 - share
    p = np.empty(n)
    for i in range(k):
        p[i] = prior * dest[i]
        p[i + k] = share * dest[i]
    p[-1] = dest[-1]
    ll = gauge
    for b in range(nb):
        if b == 0:
            scale = 0.0
            for i in range(n):
                for j in range(n):
                    v = p[i] * p[j] * fac[0, min(k, i), min(k, j)]
                    a[0, i, j] = v
                    scale += v
        else:
            scale = _forward_step(a[b - 1], tmp, a[b], k, fac[b], tr[b - 1], fid[b - 1], prior, share)
        if not scale > _MIN_MASS:
            return False
        ll += math.log(scale)
        inv = 1.0 / scale
        for i in range(n):
            for j in range(n):
                a[b, i, j] *= inv
    initial[4] = ll
    bg[nb - 1] = 2.0 * a[nb - 1, n - 1, :].sum()
    for b in range(nb - 1, 0, -1):
        h = b - 1
        scale, total, changes, starts, ends, kf, ke, ie, iy, sb, bc = _adjoint(
            bwd, tmp, new, a[h], k, fac[b], tr[h], fid[h], prior, share
        )
        if not total > _MIN_MASS or not scale > _MIN_MASS:
            return False
        inv = 2.0 / total
        edge[0, h] = changes * inv
        edge[1, h] = starts * inv
        edge[2, h] = ends * inv
        edge[3, h] = kf * inv
        edge[4, h] = ke * inv
        edge[5, h] = sb * inv
        bg[h] = bc * inv
        initial[0] += ie * inv
        initial[1] += iy * inv
        inv = 1.0 / scale
        for i in range(n):
            for j in range(n):
                bwd[i, j] = new[i, j] * inv
    fs = es = bs = 0.0
    for i in range(n):
        for j in range(k):
            fs += a[0, i, j] * bwd[i, j]
            es += a[0, i, j + k] * bwd[i, j + k]
        bs += a[0, i, n - 1] * bwd[i, n - 1]
    if not fs + es + bs > _MIN_MASS:
        return False
    initial[2] = 2.0 * es / (fs + es + bs)
    initial[3] = 2.0 * fs / (fs + es + bs)
    return True


@kernel(overloads="f64[4], f64[1], f64[3]*2, f64, b[1]:ro, f64[1]", cache=True, parallel=True, nogil=True)
def _block_stats(fac, gauge, tr, fid, share, eligible, dest):
    ns, nb = fac.shape[:2]
    edges = np.zeros((ns, 6, nb - 1))
    init = np.zeros((ns, 5))
    bg = np.zeros((ns, nb))
    safe = np.ones(ns, np.uint8)
    for s in prange(ns):
        if eligible[s]:
            safe[s] = _sample(fac[s], gauge[s], tr, fid, share, dest, edges[s], init[s], bg[s])
    return edges, init, bg, safe


class PackedBatch:
    """One immutable score triangle, expanded only when an EM step actually needs it."""

    def __init__(self, triangle: np.ndarray, labels: int):
        self.triangle = triangle
        self.labels = labels
        self._ordered = None

    def ordered(self) -> np.ndarray:
        from .emissions import unpack_emissions

        # A failed scaled step can still need the same batch for generic evaluation.
        if self._ordered is None:
            self._ordered = unpack_emissions(self.triangle, self.labels)
        return self._ordered


class Amplitudes:
    """Fixed-batch emissions for a single component fit at one calibrated strength.

    Each update visits the same immutable batches in order. Positions identify
    batches even when their upper triangles are unpacked into fresh arrays.
    The retained arrays fit the supplied budget. At most one additional
    unretained batch is materialised at once.
    """

    def __init__(self, cache_bytes: int):
        self.remaining = max(0, int(cache_bytes))
        self._kept: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def statistics(self, index, raw, transition, fidelity, share, eligible, destination):
        """Twelve E-step terms in the order consumed by fidelity._em_step, or None for generic evaluation."""
        labels = len(destination)
        entry = self._kept.get(index)
        if isinstance(raw, PackedBatch):
            if entry is None:
                raw = raw.ordered()
        elif (
            not isinstance(raw, np.ndarray)
            or raw.dtype != np.float64
            or not raw.flags.c_contiguous
            or raw.shape[1] != labels * labels
            or not raw.shape[2]
        ):
            return None
        if entry is None:
            with bounded_team(len(raw)):
                factors, gauge, safe = _prepare(ro_view(raw), labels)
            if not np.all(safe):
                return None
            size = factors.nbytes + gauge.nbytes
            if size <= self.remaining:
                self._kept[index] = (factors, gauge)
                self.remaining -= size
        else:
            factors, gauge = entry
        with bounded_team(len(factors)):
            edges, first, background, safe = _block_stats(
                factors,
                gauge,
                transition,
                fidelity,
                share,
                ro_view(np.ascontiguousarray(eligible, dtype=np.bool_)),
                destination,
            )
        if not np.all(safe):
            return None
        return (*(edges[:, i] for i in range(5)), *(first[:, i] for i in range(5)), edges[:, 5], background)
