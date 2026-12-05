"""Evidence and painting cohort genotype laws for the observation redraw.

At each site, evidence estimates an unconstrained dosage law by EM over the
observed libraries in the founder view. The update adds COHORT_PRIOR per
class, giving the MAP estimate under a Dirichlet(1 + COHORT_PRIOR) prior.
The production law reruns the same update excluding each scored library,
starting at the full-cohort solution. A library outside the founder view
or unobserved at this site already has no contribution to remove.

A painting instead supplies its posterior dosage law for every library,
including libraries without reads at the site. Averaging the other
libraries' laws needs neither an evidence EM nor pseudo-counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import prange, types

from ...contracts.likelihoods import gather_likelihoods, likelihood_window_sites
from ...contracts.observations import gather_observed
from ...core.kernels import bounded_team, kernel

COHORT_PRIOR = 0.5
"""Pseudo-observations per genotype class, preserving a positive law even with no observations."""
COHORT_MAX_ITERATIONS = 500
"""Upper bound on the EM updates of one site (iterations)."""
COHORT_TOLERANCE = 1e-10
"""Stop when the L1 change in the three probabilities falls below this value."""

_F = types.float64
_I = types.int64
_F2 = types.Array(_F, 2, "C")
_F3 = types.Array(_F, 3, "C")
_B2 = types.Array(types.boolean, 2, "C")
_LOO = types.Array(types.float32, 3, "A")


@kernel(overloads=((_F2, _I, _F, _F, _F, _F),), cache=True, nogil=True)
def _simplex_loss(rows, count, prior, q0, q1, q2):
    loss = -prior * (np.log(q0) + np.log(q1) + np.log(q2))
    for n in range(count):
        loss -= np.log(q0 * rows[n, 0] + q1 * rows[n, 1] + q2 * rows[n, 2])
    return loss


@kernel(overloads=((_F2, _I, _F, _F, _F, _F, _F),), cache=True, nogil=True)
def _simplex_map(rows, count, prior, tolerance, q0, q1, q2):
    """Damped Newton on two free probabilities of the strictly convex negative log posterior."""
    loss = _simplex_loss(rows, count, prior, q0, q1, q2)
    for _ in range(100):
        h22 = prior / (q2 * q2)
        h00, h01, h11 = prior / (q0 * q0) + h22, h22, prior / (q1 * q1) + h22
        g0, g1 = prior / q2 - prior / q0, prior / q2 - prior / q1
        for n in range(count):
            l0, l1, l2 = rows[n]
            inv = 1.0 / (q0 * l0 + q1 * l1 + q2 * l2)
            a, b = (l0 - l2) * inv, (l1 - l2) * inv
            g0 -= a
            g1 -= b
            h00 += a * a
            h01 += a * b
            h11 += b * b
        determinant = h00 * h11 - h01 * h01
        step0 = (h01 * g1 - h11 * g0) / determinant
        step1 = (h01 * g0 - h00 * g1) / determinant
        step2 = -step0 - step1
        if abs(step0) + abs(step1) + abs(step2) <= tolerance:
            return q0, q1, q2
        scale = 1.0
        if step0 < 0:
            scale = min(scale, -0.99 * q0 / step0)
        if step1 < 0:
            scale = min(scale, -0.99 * q1 / step1)
        if step2 < 0:
            scale = min(scale, -0.99 * q2 / step2)
        slope = g0 * step0 + g1 * step1
        slack = 8 * np.finfo(np.float64).eps * max(1.0, abs(loss))
        while scale > 1e-12:
            p0, p1, p2 = q0 + scale * step0, q1 + scale * step1, q2 + scale * step2
            trial = _simplex_loss(rows, count, prior, p0, p1, p2)
            if trial <= loss + 1e-4 * scale * slope + slack:
                q0, q1, q2, loss = p0, p1, p2, trial
                break
            scale *= 0.5
        else:
            break
    raise ValueError("evidence simplex MAP failed to converge")


@kernel(overloads=((_F2, _I, _I, _F, _I, _F, _F, _F, _F),), cache=True, nogil=True)
def _fit_site(rows, count, omit, prior, iterations, tolerance, q0, q1, q2):
    """One EM trajectory on compact observed rows; omit is count for the full fit."""
    denominator = count - (omit < count) + 3.0 * prior
    # Swap the omitted row past the scan, then restore it for the next fit.
    last = count - 1
    if omit < count:
        for g in range(3):
            rows[omit, g], rows[last, g] = rows[last, g], rows[omit, g]
        last -= 1
    capped = True
    for _ in range(iterations):
        post0, post1, post2 = prior, prior, prior
        for n in range(last + 1):
            w0 = q0 * rows[n, 0]
            w1 = q1 * rows[n, 1]
            w2 = q2 * rows[n, 2]
            z = w0 + w1 + w2
            inv = 1.0 / z
            post0 += w0 * inv
            post1 += w1 * inv
            post2 += w2 * inv
        n0, n1, n2 = post0 / denominator, post1 / denominator, post2 / denominator
        change = abs(n0 - q0) + abs(n1 - q1) + abs(n2 - q2)
        q0, q1, q2 = n0, n1, n2
        if change < tolerance:
            capped = False
            break
    if capped:
        q0, q1, q2 = _simplex_map(rows, last + 1, prior, tolerance, q0, q1, q2)
    if omit < count:
        for g in range(3):
            rows[omit, g], rows[count - 1, g] = rows[count - 1, g], rows[omit, g]
    return q0, q1, q2, capped


@kernel(overloads=((_F3, _B2, _I, _F2, types.Array(_I, 1, "C")),), cache=True, nogil=True)
def _observed_rows(likelihoods, observed, site, rows, index):
    """Gather a site's observed rows once for all EM trajectories."""
    count = 0
    for n in range(len(rows)):
        index[n] = -1
        if observed[n, site]:
            rows[count] = likelihoods[n, site]
            # A zero row carries no information about the genotype probabilities.
            if rows[count, 0] + rows[count, 1] + rows[count, 2] > 0.0:
                index[n] = count
                count += 1
    return count


@kernel(overloads=tuple((_F3, _B2, _F, _I, _F, _F2, out) for out in
                        (types.none, _LOO, types.Array(types.float32, 3, "C"))), cache=True, nogil=True)
def _fit_window(likelihoods, observed, prior, iterations, tolerance, full, loo):
    """Fill full and optional leave-one-out laws for an independent site window."""
    samples, width = observed.shape
    rows = np.empty((samples, 3), dtype=np.float64)
    index = np.empty(samples, dtype=np.int64)
    full_caps, loo_caps, loo_fits = 0, 0, 0
    for site in range(width):
        count = _observed_rows(likelihoods, observed, site, rows, index)
        q0, q1, q2, capped = _fit_site(rows, count, count, prior, iterations, tolerance, 1 / 3, 1 / 3, 1 / 3)
        full_caps += capped
        full[site, 0], full[site, 1], full[site, 2] = q0, q1, q2
        if loo is not None:
            for n in range(samples):
                if index[n] >= 0:
                    p0, _, p2, capped = _fit_site(rows, count, index[n], prior, iterations, tolerance, q0, q1, q2)
                    loo_caps += capped
                else:
                    p0, p2 = q0, q2
                loo[n, site, 0], loo[n, site, 1] = p0, p2
            loo_fits += count
    return full_caps, loo_caps, loo_fits


def _fit_sites(likelihoods, observed, prior, iterations, tolerance, out):
    """The full-cohort EM, also used by the brute-force leave-one-out reference."""
    _fit_window(likelihoods, observed, prior, iterations, tolerance, out, None)


def _frequencies(likelihoods, observed, n_sites, excluded, map_work, loo, diagnostics=None):
    keep = None if excluded is None or not np.any(excluded) else ~np.asarray(excluded, dtype=np.bool_)
    width = likelihood_window_sites(likelihoods) if not isinstance(likelihoods, np.ndarray) else 4096
    windows = [(start, min(n_sites, start + width)) for start in range(0, n_sites, width)]
    full = np.empty((n_sites, 3), dtype=np.float64)

    def window(bounds):
        start, stop = bounds
        columns = np.arange(start, stop)
        gl = np.ascontiguousarray(gather_likelihoods(likelihoods, columns), dtype=np.float64)
        seen = np.ascontiguousarray(gather_observed(observed, columns), dtype=np.bool_)
        if keep is not None:
            seen = np.ascontiguousarray(seen & keep[:, None])
        return _fit_window(
            gl, seen, COHORT_PRIOR, COHORT_MAX_ITERATIONS, COHORT_TOLERANCE,
            full[start:stop], None if loo is None else loo[:, start:stop],
        )

    # Workers have disjoint windows and write directly into the contig output.
    full_caps, loo_caps, loo_fits = 0, 0, 0
    for full_count, loo_count, fits in map_work(window, windows):
        full_caps += full_count
        loo_caps += loo_count
        loo_fits += fits
    if diagnostics is not None:
        diagnostics.update(full_fits=n_sites, loo_fits=loo_fits, full_em_capped=full_caps, loo_em_capped=loo_caps)
    return full


def cohort_genotype_frequencies(likelihoods, observed, n_sites: int, *, excluded=None, map_work=map) -> np.ndarray:
    """Full-cohort float64[L, 3] genotype law, used by reference comparisons."""
    return _frequencies(likelihoods, observed, n_sites, excluded, map_work, None)


def leave_one_out_frequencies(
    likelihoods, observed, n_sites: int, *, excluded=None, map_work=map, full_cohort: bool = False,
    diagnostics: dict | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact evidence leave-one-out laws float32[N, L, 2], storing dosages 0 and 2."""
    loo = np.empty((likelihoods.shape[0], n_sites, 2), dtype=np.float32)
    full = _frequencies(likelihoods, observed, n_sites, excluded, map_work, loo, diagnostics)
    return (full, loo) if full_cohort else loo


def dosage_frequencies(homozygotes: np.ndarray) -> np.ndarray:
    """Expand the two stored homozygote probabilities in float64 at a bounded window."""
    p0, p2 = np.moveaxis(np.asarray(homozygotes, dtype=np.float64), -1, 0)
    return np.stack((p0, np.maximum(0.0, (1.0 - p0) - p2), p2), axis=-1)


def dosage_window(source, left: int, right: int) -> np.ndarray:
    """Borrow or compute a sample's three dosage columns over one window."""
    if source is None:
        return np.full((right - left, 3), 1.0 / 3.0)
    if callable(source):
        return source(left, right)
    return np.ascontiguousarray(source[left:right])


def gather_laws(source, columns, samples=slice(None)):
    """Read compact dosage laws in the caller's sample and marker order. A C-contiguous float32 or float64 array
    [N, L, D] is gathered at integer marker indices in parallel on the calling thread's Numba team (_gather_into, the
    same values)."""
    if isinstance(source, np.ndarray):
        rows = _row_index(source, samples)
        index = np.asarray(columns)
        if (rows is not None and source.ndim == 3 and index.ndim == 1 and np.issubdtype(index.dtype, np.integer)
                and (not len(index) or 0 <= index.min() <= index.max() < source.shape[1])):
            out = np.empty((len(rows), len(index), source.shape[2]), dtype=source.dtype)
            with bounded_team(len(rows) * -(-len(index) // LEAVE_ONE_OUT_BLOCK)):
                _gather_into(source, rows, np.require(index, dtype=np.int64, requirements=("C", "W")), out)
            return out
        if isinstance(samples, slice):
            return source[samples, columns]
        return source[np.asarray(samples)[:, None], np.asarray(columns)[None, :]]
    return source.gather(samples, columns)


def _row_index(source: np.ndarray, samples) -> np.ndarray | None:
    """int64 row indices of ``samples`` (a slice or a non-negative integer array) into a C-contiguous float32 or
    float64 array ``source``, or None where the parallel gathers do not apply."""
    if not (source.dtype in (np.float32, np.float64) and source.flags.c_contiguous):
        return None
    if isinstance(samples, slice):
        return np.arange(len(source), dtype=np.int64)[samples]
    index = np.asarray(samples)
    if index.ndim == 1 and np.issubdtype(index.dtype, np.integer) and (
            not len(index) or 0 <= index.min() <= index.max() < len(source)):
        return np.require(index, dtype=np.int64, requirements=("C", "W"))
    return None  # NumPy indexing then wraps or refuses the out-of-range indices as before


@kernel(overloads=tuple((types.Array(dtype, 3, "C", readonly=readonly), types.Array(_I, 1, "C"),
                         types.Array(_I, 1, "C"), types.Array(dtype, 3, "C"))
                        for dtype in (types.float32, _F) for readonly in (False, True)),
        cache=True, parallel=True, nogil=True)
def _gather_into(source, rows, columns, out):
    """out[i, j] = source[rows[i], columns[j]] in parallel over rows and column blocks."""
    n, m, depth = out.shape
    blocks = (m + LEAVE_ONE_OUT_BLOCK - 1) // LEAVE_ONE_OUT_BLOCK
    for task in prange(n * blocks):
        i, block = task // blocks, task % blocks
        r = rows[i]
        for j in range(block * LEAVE_ONE_OUT_BLOCK, min(m, (block + 1) * LEAVE_ONE_OUT_BLOCK)):
            c = columns[j]
            for k in range(depth):
                out[i, j, k] = source[r, c, k]


@dataclass(frozen=True)
class CohortColumns:
    """Borrow a cohort and expose a local marker axis without copying its laws."""

    source: object
    columns: np.ndarray

    def gather(self, samples, columns):
        return gather_laws(self.source, self.columns[columns], samples)


@dataclass(frozen=True)
class GenotypePredictions:
    sites: np.ndarray
    own: np.ndarray
    sums: np.ndarray


@dataclass(frozen=True)
class PaintingCohort:
    """Painting leave-one-out with the exact evidence law on uncovered markers."""

    evidence: np.ndarray
    predictions: tuple[GenotypePredictions, ...]

    def gather(self, samples, columns):
        selected = tuple(np.searchsorted(piece.sites, columns) for piece in self.predictions)
        result = None
        for piece, index in zip(self.predictions, selected, strict=True):
            found = index < len(piece.sites)
            found[found] = piece.sites[index[found]] == columns[found]
            if not np.any(found):
                continue
            use = index[found]
            predicted = _leave_one_out_rows(piece.own, piece.sums, samples, use)
            if np.all(found):
                return predicted
            if result is None:
                result = np.array(gather_laws(self.evidence, columns, samples), dtype=np.float64, copy=True)
            result[:, found] = predicted
        return gather_laws(self.evidence, columns, samples) if result is None else result


def painting_cohort(painting, evidence_positions, evidence_laws):
    """Use the finished painting's predictions, including those of libraries without reads."""
    pieces = tuple(
        GenotypePredictions(
            np.searchsorted(evidence_positions, component.states.positions), component.genotype_laws,
            component.genotype_laws.sum(axis=0, dtype=np.float64),
        )
        for component in painting.components if component.genotype_laws is not None
    )
    return PaintingCohort(evidence_laws, pieces)


def painting_leave_one_out(own: np.ndarray, total: np.ndarray, samples: int) -> np.ndarray:
    """Use the sum of predicted dosage laws at each site to exclude the scored library."""
    return (total - own) / (samples - 1)


# Columns per work item of the parallel leave-one-out gather (dimension-only scheduling: no effect on any value).
LEAVE_ONE_OUT_BLOCK = 4096


def _leave_one_out_signatures():
    out = []
    for dtype in (types.float32, _F):
        for readonly_own in (False, True):
            for readonly_sums in (False, True):
                out.append((types.Array(dtype, 3, "C", readonly=readonly_own),
                            types.Array(_F, 2, "C", readonly=readonly_sums), types.Array(_I, 1, "C"),
                            types.Array(_I, 1, "C"), _F, _F3))
    return tuple(out)


@kernel(overloads=_leave_one_out_signatures(), cache=True, parallel=True, nogil=True)
def _leave_one_out_into(own, sums, rows, columns, divisor, out):
    """out[i, j] = (sums[columns[j]] - own[rows[i], columns[j]]) / divisor in float64, in parallel over rows and column
    blocks: painting_leave_one_out of gather_laws(own, columns, rows), the same operations per value."""
    n, m, depth = out.shape
    blocks = (m + LEAVE_ONE_OUT_BLOCK - 1) // LEAVE_ONE_OUT_BLOCK
    for task in prange(n * blocks):
        i, block = task // blocks, task % blocks
        r = rows[i]
        for j in range(block * LEAVE_ONE_OUT_BLOCK, min(m, (block + 1) * LEAVE_ONE_OUT_BLOCK)):
            c = columns[j]
            for k in range(depth):
                out[i, j, k] = (sums[c, k] - np.float64(own[r, c, k])) / divisor


def _leave_one_out_rows(own, sums, samples, columns: np.ndarray) -> np.ndarray:
    """painting_leave_one_out(gather_laws(own, columns, samples), sums[columns], len(own)): one parallel gather on the
    calling thread's Numba team (_leave_one_out_into, the same values) for C-contiguous float32 or float64 laws own
    [N, L, D] and float64 sums [L, D] at a slice or integer index array of samples; any other input takes the NumPy
    steps."""
    rows = None
    if (isinstance(own, np.ndarray) and own.ndim == 3 and isinstance(sums, np.ndarray) and sums.ndim == 2
            and sums.dtype == np.float64 and sums.flags.c_contiguous and sums.shape == own.shape[1:] and len(own) > 1):
        rows = _row_index(own, samples)
    if rows is None:
        return painting_leave_one_out(gather_laws(own, columns, samples), sums[columns], len(own))
    columns = np.require(columns, dtype=np.int64, requirements=("C", "W"))
    if len(columns) and not 0 <= columns.min() <= columns.max() < own.shape[1]:
        return painting_leave_one_out(gather_laws(own, columns, samples), sums[columns], len(own))
    out = np.empty((len(rows), len(columns), own.shape[2]))
    with bounded_team(len(rows) * -(-len(columns) // LEAVE_ONE_OUT_BLOCK)):
        _leave_one_out_into(own, sums, rows, columns, float(len(own) - 1), out)
    return out
