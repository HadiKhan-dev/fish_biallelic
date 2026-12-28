"""Independent evaluation of known diploid truth. No inference or simulation imports."""

import math
from dataclasses import dataclass
from functools import cache
from operator import index

import numpy as np
from numpy.typing import ArrayLike

from ._arrays import check_entries


@dataclass(frozen=True)
class DiploidScore:
    """Add these totals across independent sample tiles or chromosomes before taking ratios."""

    genotypes: int
    called_genotypes: int
    missing_genotypes: int
    genotype_errors: int
    truth_hets: int
    correct_hets: int
    phased_hets: int
    scored_sets: int
    phase_site_errors: int
    truth_pairs: int
    covered_pairs: int
    pair_switches: int
    comparisons: int
    switches: int
    genotype_brier_sum: float


def _row(t, c, weights, phased, cuts, counts):
    """Traverse one sample in marker order. A NaN flags invalid data to the caller."""
    called = errors = hets = correct_hets = scored = sets = site_errors = 0
    covered = pair_switches = switches = 0
    size = opposite = 0
    previous_scored = last_flip = False
    loss = correction = 0.0
    for j in range(len(t)):
        a, b = int(t[j, 0]), int(t[j, 1])
        x, y = int(c[j, 0]), int(c[j, 1])
        if not (0 <= a <= 1 and 0 <= b <= 1 and -1 <= x <= 1 and -1 <= y <= 1):
            return math.nan
        dosage = a + b

        # Score even withheld genotypes. Divide by the largest mass first
        # so three near-maximum or subnormal weights normalize safely.
        p, q, r = float(weights[j, 0]), float(weights[j, 1]), float(weights[j, 2])
        peak = max(p, q, r)
        if not (0 <= p and 0 <= q and 0 <= r and 0 < peak < math.inf):
            return math.nan
        p, q, r = p / peak, q / peak, r / peak
        total = p + q + r
        p = p / total - (dosage == 0)
        q = q / total - (dosage == 1)
        r = r / total - (dosage == 2)
        term = (p * p + q * q + r * r) - correction
        updated = loss + term
        correction = (updated - loss) - term
        loss = updated

        # A boundary closes the preceding set even on an unscored site.
        if j and cuts[j - 1]:
            site_errors += min(opposite, size - opposite)
            size = opposite = 0
            previous_scored = False
        present = x >= 0 and y >= 0
        correct = present and x + y == dosage
        called += present
        errors += present and not correct
        if dosage != 1:
            continue
        hets += 1
        correct_hets += correct
        # The last scored orientation bridges a lost true heterozygote.
        # A direct pair also requires that the previous true het was scored.
        released = correct and bool(phased[j])
        if released:
            flip = a != x
            if size == 0:
                sets += 1
            else:
                changed = flip != last_flip
                switches += changed
                covered += previous_scored
                pair_switches += previous_scored and changed
            last_flip = flip
            size += 1
            opposite += flip
            scored += 1
        previous_scored = released

    site_errors += min(opposite, size - opposite)
    counts[:] = (called, errors, hets, correct_hets, scored, sets, site_errors,
                 max(0, hets - 1), covered, pair_switches, switches)
    return loss


def _scan(t, c, weights, phased, cuts, counts, losses):
    for i in range(len(t)):
        losses[i] = _row(t[i], c[i], weights[i], phased[i], cuts[i], counts[i])


@cache
def _kernels():
    """Use the same row calculation for independent samples on one or more CPUs."""
    from numba import njit
    from numba.extending import register_jitable

    register_jitable(_row)

    @njit(cache=True, nogil=True)
    def threaded(t, c, weights, phased, cuts, counts, losses):
        for i in range(len(t)):
            losses[i] = _row(t[i], c[i], weights[i], phased[i], cuts[i], counts[i])

    return njit(cache=True, nogil=True)(_scan), threaded


def _inputs(truth, calls, genotype_weights, phased, breaks):
    check_entries((truth, calls, genotype_weights, phased, breaks), allow_flags=True)
    t, c, w, phase, cuts = map(np.asarray, (truth, calls, genotype_weights, phased, breaks))
    if t.ndim != 3 or t.shape[-1] != 2 or not t.size or c.shape != t.shape:
        raise ValueError("truth and calls must have matching positive sample, site and two-copy axes")
    n, length = t.shape[:2]
    if w.shape != (n, length, 3) or np.iscomplexobj(w):
        raise ValueError("supply three real genotype weights per sample and site")
    if phase.shape != (n, length) or cuts.shape != (n, length - 1):
        raise ValueError("supply one phase flag per site and one break flag per gap for each sample")
    # Validate before narrowing. The scan checks native int8 alleles itself.
    for alleles, low in ((t, 0), (c, -1)):
        if alleles.dtype.kind not in "iu":
            raise ValueError("truth and calls must contain integer alleles")
        if alleles.dtype != np.int8 and (alleles.min() < low or alleles.max() > 1):
            raise ValueError("expected integer alleles 0 or 1, or -1 in missing calls")
    for flags in (phase, cuts):
        if flags.dtype != np.bool_ and not np.all((flags == 0) | (flags == 1)):
            raise ValueError("phase and break flags must be binary")

    def readonly(a, dtype):
        # A private view gives one compiled signature without changing the
        # caller's flags or copying already aligned, contiguous input arrays.
        view = np.require(a, dtype, ["C", "A"]).view()
        view.flags.writeable = False
        return view

    return (readonly(t, np.int8), readonly(c, np.int8), readonly(w, np.float64),
            readonly(phase, np.bool_), readonly(cuts, np.bool_))


def score_diploids(
    truth: ArrayLike, calls: ArrayLike, genotype_weights: ArrayLike, phased: ArrayLike, breaks: ArrayLike,
    *, threads: int = 1,
) -> DiploidScore:
    """Evaluate aligned samples and ordered sites on one complete truth chromosome.

    truth and calls [N,L,2] contain integer alleles 0/1. A missing called
    allele (-1) withholds its whole genotype. genotype_weights [N,L,3] are
    relative posterior masses for 0, 1 or 2 alternate alleles at every cell.
    phased [N,L] indicates released phase. breaks [N,L-1] separates adjacent
    sites into different phase sets. Both flags use booleans or 0/1.
    Supply complete arrays with no masked values.

    Compare adjacent true heterozygotes and consecutive scored sites within
    sets separately. Each scored set can exchange its two copies as a unit.
    See docs/haploom.md for denominators. Inputs are read only. Invalid data
    raise ValueError. O(N L) work, O(N) scratch plus input conversions.
    Threads bound parallel samples. Arbitrary marker tiles cannot be pooled.
    """
    try:
        team = index(threads)
        if team < 1:
            raise ValueError("threads must be positive")
        data = _inputs(truth, calls, genotype_weights, phased, breaks)
    except (TypeError, OverflowError) as exc:
        raise ValueError("expected numeric arrays and an integer thread count") from exc

    n, length = data[0].shape[:2]
    counts = np.empty((n, 11), dtype=np.int64)
    losses = np.empty(n)
    team = min(n, team)
    # The five-cell command example and smaller checks need only NumPy.
    # Run the same scan directly to avoid importing and starting the JIT.
    if n * length <= 5:
        _scan(*data, counts, losses)
    elif team == 1:
        _kernels()[0](*data, counts, losses)
    else:
        from concurrent.futures import ThreadPoolExecutor

        scan = _kernels()[0]
        t, c, w, phase, cuts = data

        def chunk(block):
            a, b = block * n // team, (block + 1) * n // team
            scan(t[a:b], c[a:b], w[a:b], phase[a:b], cuts[a:b], counts[a:b], losses[a:b])

        if not scan.signatures:
            chunk(0)
            with ThreadPoolExecutor(max_workers=team - 1) as pool:
                futures = [pool.submit(chunk, block) for block in range(1, team)]
                for future in futures:
                    future.result()
        else:
            with ThreadPoolExecutor(max_workers=team - 1) as pool:
                futures = [pool.submit(chunk, block) for block in range(1, team)]
                chunk(0)
                for future in futures:
                    future.result()

    loss = math.fsum(losses)
    if not math.isfinite(loss):
        raise ValueError("invalid alleles or weights: supply finite nonnegative weights with positive total")
    (called, errors, hets, correct, scored, sets, site_errors,
     pairs, covered, pair_switches, switches) = counts.sum(axis=0).tolist()
    return DiploidScore(
        genotypes=n * length, called_genotypes=called, missing_genotypes=n * length - called,
        genotype_errors=errors, truth_hets=hets, correct_hets=correct, phased_hets=scored,
        scored_sets=sets, phase_site_errors=site_errors, truth_pairs=pairs, covered_pairs=covered,
        pair_switches=pair_switches, comparisons=scored - sets, switches=switches,
        genotype_brier_sum=loss,
    )
