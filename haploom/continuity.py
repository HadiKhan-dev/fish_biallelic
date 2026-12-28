"""Likelihood of a specified arrangement of diploid founder paths across blocks."""

import math
from collections.abc import Sequence
from functools import cache
from itertools import chain
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._arrays import check_entries, real_array
from .panels import PanelSupport, panel_support


def _accumulate(high, low, value):
    """Add a finite term, retaining the bits lost to binary64 rounding."""
    result = high + value
    change = result - high
    return result, low + ((high - (result - change)) + (value - change))


def _observe(evidence, local, q, last, high, low, row, scale):
    """Accumulate one block for a single sample, then cross its outgoing gap."""
    # Even unselected local evidence and later blocks of an impossible
    # sample must have a valid conditional likelihood in both orders.
    for i in range(len(evidence)):
        for j in range(i, len(evidence)):
            x = evidence[i, j]
            if x == math.inf or x != evidence[j, i]:
                return False
    if scale[0] == -math.inf:
        return True

    # A zero-reset tract is one emission per state. A late hard zero
    # can exclude the apparent winner, so keep each state's low part.
    k = len(local)
    peak, remainder = -math.inf, 0.0
    z = 0
    for i in range(k):
        for j in range(i, k):
            x = evidence[local[i], local[j]]
            if x == -math.inf or high[z] == -math.inf:
                high[z], low[z] = -math.inf, 0.0
            else:
                h, l = _accumulate(high[z], low[z], x)
                # A large shared offset can leave the winning contrast
                # entirely in l. Renormalize before choosing the peak.
                if q > 0 or last:
                    h, l = _accumulate(h, 0.0, l)
                high[z], low[z] = h, l
                if h > peak or (h == peak and l > remainder):
                    peak, remainder = h, l
            z += 1
    if peak == -math.inf:
        scale[0], scale[1] = -math.inf, 0.0
        return True
    if q == 0 and not last:
        return True

    # Each packed cell represents one ordered weight. Off-diagonals
    # contribute to two row sums and twice to the total.
    a, b = _accumulate(scale[0], scale[1], peak)
    a, b = _accumulate(a, b, remainder)
    # A separate maximum per row keeps tiny marginals finite even when
    # the corresponding state is far below the global maximum.
    row[:, 0] = -math.inf
    row[:, 1:] = 0.0
    total = error = 0.0
    uniform = True
    z = 0
    for i in range(k):
        for j in range(i, k):
            x = (high[z] - peak) + (low[z] - remainder)
            high[z], low[z] = x, 0.0
            uniform = uniform and x == 0.0
            if not last and q < 1:
                row[i, 0] = max(row[i, 0], x)
                row[j, 0] = max(row[j, 0], x)
            mass = math.exp(x) * (1 if i == j else 2)
            total, error = _accumulate(total, error, mass)
            z += 1
    log_total = math.log(total + error)
    if uniform and not last:
        # An exactly uniform message is stationary at every redraw rate.
        # Repeatedly computing that identity can accumulate spurious odds.
        scale[0], scale[1] = a, b
        return True
    if last or q == 1:
        # A full redraw erases the incoming slot identities.
        a, b = _accumulate(a, b, log_total)
        if not last:
            a, b = _accumulate(a, b, -math.log(k * k))
            high[:] = 0.0
    else:
        # For symmetric M with marginal r and total S, a=1-q, u=q/K,
        # prediction(i,j) = a² M_ij + c_i + c_j, c_i = au r_i + u² S/2.
        # Work entirely in logs here. Even q/K can round to zero.
        stay = math.log1p(-q)
        redraw = math.log(q) - math.log(k)
        both = 2 * redraw + log_total - math.log(2.0)
        z = 0
        for i in range(k):
            for j in range(i, k):
                x = high[z]
                if x != -math.inf:
                    row[i, 1], row[i, 2] = _accumulate(row[i, 1], row[i, 2], math.exp(x - row[i, 0]))
                    if i != j:
                        row[j, 1], row[j, 2] = _accumulate(row[j, 1], row[j, 2], math.exp(x - row[j, 0]))
                z += 1
        for i in range(k):
            marginal = row[i, 0]
            if marginal != -math.inf:
                marginal += math.log(row[i, 1] + row[i, 2])
            row[i, 0] = np.logaddexp(stay + redraw + marginal, both)
        z = 0
        for i in range(k):
            for j in range(i, k):
                # Keep the two copies interchangeable in the reduction.
                x = 2 * stay + high[z]
                y, w = max(row[i, 0], row[j, 0]), min(row[i, 0], row[j, 0])
                if y > x:
                    x, y = y, x
                high[z] = x + math.log1p(math.exp(y - x) + math.exp(w - x))
                z += 1
    scale[0], scale[1] = a, b
    return True


# Group eight resident views to amortize team barriers across short
# blocks. Pad references only, never the underlying evidence or paths.
_BATCH = 8


def _sample(blocks, local, q, first, stop, high, low, rows, scale, s):
    for b in range(first, stop):
        last = b + 1 == len(local)
        gap = 0.0 if last else float(q[b])
        if not _observe(blocks[b - first][s], local[b], gap, last, high[s], low[s], rows[s], scale[s]):
            return False
    return True


def _serial(blocks, local, q, first, stop, high, low, rows, scale):
    for s in range(len(scale)):
        if not _sample(blocks, local, q, first, stop, high, low, rows, scale, s):
            return False
    return True


@cache
def _kernels():
    from numba import njit
    from numba.extending import register_jitable

    register_jitable(_accumulate)
    register_jitable(_observe)
    register_jitable(_sample)

    @njit(cache=True, nogil=True)
    def threaded(blocks, local, q, first, stop, high, low, rows, scale):
        for s in range(len(scale)):
            if not _sample(blocks, local, q, first, stop, high, low, rows, scale, s):
                return False
        return True

    return njit(cache=True, nogil=True)(_serial), threaded


def _run_batch(pool, step, packed, local, q, first, stop, high, low, rows, scale, team):
    n = len(scale)

    def chunk(lane):
        a, c = lane * n // team, (lane + 1) * n // team
        return bool(step(
            tuple(blk[a:c] for blk in packed),
            local, q, first, stop,
            high[a:c], low[a:c], rows[a:c], scale[a:c],
        ))

    if not step.signatures:
        valid = chunk(0)
        futures = [pool.submit(chunk, lane) for lane in range(1, team)]
    else:
        futures = [pool.submit(chunk, lane) for lane in range(1, team)]
        valid = chunk(0)
    for future in futures:
        valid = future.result() and valid
    return valid


def _path_terms(blocks, paths, reset, threads):
    """Stream one block at a time, preserving the low part until panel comparison."""
    try:
        team = index(threads)
        count = len(blocks)
        check_entries(paths, allow_flags=True)
        slots = np.asarray(paths)
        q = real_array(reset, "reset probabilities", probability=True)
    except (TypeError, OverflowError) as exc:
        raise ValueError("expected block sequences, integer paths, numeric reset and integer threads") from exc
    if team < 1:
        raise ValueError("threads must be positive")
    if not count or slots.ndim != 2 or slots.shape[1] != count or not len(slots):
        raise ValueError("paths must have one or more slots and a column for each nonempty block")
    if slots.dtype.kind not in "iu" or slots.min() < 0 or slots.max() > np.iinfo(np.int64).max:
        raise ValueError("paths must contain nonnegative integer row indices")
    if q.shape != (count - 1,) or not np.all((q >= 0) & (q <= 1)):
        raise ValueError("supply one reset probability in [0, 1] per gap")

    k = len(slots)
    local = np.require(slots.T, np.int64, ["C", "A"]).view()
    local.flags.writeable = False
    q = q.view()
    q.flags.writeable = False
    batch = []
    pool = None
    try:
        for b, block in enumerate(blocks):
            evidence = real_array(block, "log evidence").view()
            evidence.flags.writeable = False
            if evidence.ndim != 3 or evidence.shape[1] != evidence.shape[2] or not len(evidence):
                raise ValueError("each block needs a square diploid evidence matrix for each sample")
            if local[b].max() >= evidence.shape[1]:
                raise ValueError(f"path refers to a missing local row at block {b}")
            if b == 0:
                n = len(evidence)
                # Initialize before parallel updates. Simultaneous page
                # faults on large zero-filled mappings can dominate CPU.
                high = np.full((n, k * (k + 1) // 2), 0.0)
                low = np.full_like(high, 0.0)
                rows = np.empty((n, k, 3))
                scale = np.zeros((n, 2))
                scale[:, 0] = -math.log(k * k)
                team = min(team, n)
                # Run the documented two-sample example without JIT startup.
                small = n * count * k * k <= 24
                if not small and team > 1:
                    from concurrent.futures import ThreadPoolExecutor

                    pool = ThreadPoolExecutor(max_workers=team - 1)
            elif len(evidence) != n:
                raise ValueError("all blocks must describe the same sample axis")
            batch.append(evidence)
            # A converted block ends the batch, bounding conversion space
            # even on strided or heterogeneous inputs.
            if (len(batch) < _BATCH and b + 1 < count and isinstance(block, np.ndarray)
                    and np.shares_memory(block, evidence)):
                continue
            stop = b + 1
            first = stop - len(batch)
            direct = small and all(x.size <= 24 for x in batch)
            batch.extend([evidence] * (_BATCH - len(batch)))
            packed = tuple(batch)
            if direct:
                valid = _serial(packed, local, q, first, stop, high, low, rows, scale)
            elif pool is None:
                valid = _kernels()[0](packed, local, q, first, stop, high, low, rows, scale)
            else:
                valid = _run_batch(pool, _kernels()[1], packed, local, q, first, stop, high, low, rows, scale, team)
            if not valid:
                raise ValueError("log evidence must be symmetric with finite values or -inf")
            batch.clear()
            del evidence
    except (TypeError, OverflowError) as exc:
        raise ValueError("expected numeric log evidence on the documented axes") from exc
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    return scale.T


def path_log_likelihood(
    blocks: Sequence[ArrayLike],
    paths: ArrayLike,
    reset: ArrayLike,
    *, threads: int = 1,
) -> NDArray[np.float64]:
    """Score a supplied panel, returning a new natural log likelihood per sample.

    Each block holds symmetric log evidence [sample, local row, local row]
    conditional on the ordered diploid pair. Zero is neutral and -inf impossible.
    Integer paths [slot, block] select a local row for every founder slot. Two
    initial slots are independently uniform. At each gap, each copy redraws a
    uniform slot with the supplied probability reset[gap], possibly the same one.
    Blocks are conditionally independent given the paths of both copies.

    threads limits concurrent samples and defaults to one.
    Samples form an independent unit of work for caller-controlled tiling. No
    aggregation or assumption of independent individuals is needed. For a tile
    of N samples, B blocks and K slots the chain takes O(N B K²) work.
    Reading and checking all R_b local rows adds O(N sum_b R_b²) work.
    Allow O(N (K² + max_b R_b²) + K B) scratch beyond resident inputs.
    Inputs are never modified. Compare panels on the same observations
    and likelihood scales. A score alone does not recover conditional paths.
    """
    scale, residual = _path_terms(blocks, paths, reset, threads)
    return scale + residual


def compare_paths(
    blocks: Sequence[ArrayLike],
    panels: Sequence[ArrayLike],
    reset: ArrayLike,
    prior: Sequence[float],
    *, threads: int = 1,
) -> PanelSupport:
    """Compare supplied panels for independent diploids sharing one panel.

    Use the block log likelihoods and gap probabilities of path_log_likelihood.
    Each panel is a complete [slot, block] matrix, possibly with a different
    slot count. Supply one finite nonnegative prior mass per panel. Divide
    the mass of an equivalent hypothesis among its repeated representations.
    Return immutable joint log likelihoods and posterior masses in input order.
    Invalid evidence or zero total support raises ValueError.

    threads limits concurrent samples and defaults to one.
    This small comparison traverses explicit hypotheses one at a time, reusing
    the working set of the largest panel. It does not generate candidates.
    """
    try:
        prior = real_array(prior, "prior masses")
        if prior.ndim != 1:
            raise ValueError("expected one prior per panel")
        scores, residuals = [], []
        for paths in panels:
            # The absolute joint score can be too large to retain the
            # log odds. Carry its rounding residual until panels are compared.
            terms = _path_terms(blocks, paths, reset, threads)
            joint = math.fsum(chain.from_iterable(terms))
            scores.append(joint)
            residuals.append(
                math.fsum(chain.from_iterable((*terms, (-joint,)))) if math.isfinite(joint) else 0.0
            )
        return panel_support(scores, prior, residuals)
    except (TypeError, OverflowError) as exc:
        raise ValueError("expected numeric arrays with the documented axes") from exc
