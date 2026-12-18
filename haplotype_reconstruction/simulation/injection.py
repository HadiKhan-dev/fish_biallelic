"""Injected outliers (gate G1i, ADVICE2 11.4): replace ordered genotypes before any read is drawn.

For sample n and site s, with probability r, the ORDERED genotype (h0, h1) of the sample at the site is replaced by a
draw from the ordered cohort law (q0; q1 / 2, q1 / 2; q2) of the simulated cohort at that site (q the genotype shares of
the analysed samples' original haplotypes). Both read samplers then read the replaced alleles: the independent-site
sampler draws its counts from the replaced genotype. The paired sampler keeps its fragments, their homologue
assignments and error draws, and every retained fragment covering s reads the
replaced allele of its own homologue (cross-site allele noise preserved). A redraw that returns the same genotype is
part of the model.

In paired sampling the draws for mapping, duplicates and base errors do not depend on genotype. With reference
bias, a replacement can still change whether a mate aligns and hence the observations at other sites it covers.
The guarantee applies to the fragment sampler with fixed geometry, targets, physical presence and donor choices.

Patterns (``ReadModel.injected_outlier_pattern``) at the setting r:
* uniform: every sample and site at r;
* heterogeneous: each sample is heavy with probability about 1 / 10 (a hash of its id, not a fixed quota), heavy samples
  at 10 r_low and the rest at r_low, r_low = r / 1.9. The cohort mean is r only when exactly a tenth is heavy; with H
  heavy samples of N it is r (1 + 9 H / N) / 1.9. The heavy probability 10 r / 1.9 must not exceed 1 (r <= 0.19);
* clustered: runs of five consecutive sites start with probability r / 5 per sample and site; each site of a run is
  replaced by its own independent draw. Away from the contig ends a site is replaced with probability
  1 - (1 - r / 5) ** 5, slightly below r;
* misspecified: as uniform, but half of the replacements are forced heterozygous ((0, 1) or (1, 0) at 1 / 2 each);
* stretch: unexplained stretches of one homologue (model audit section D, release 4.30). Each of a sample's two
  homologues independently follows a stationary discrete Boolean model of geometric stretches (mean STRETCH_SITES
  sites, including left-boundary residual stretches) calibrated with per-homologue hazard -log(1 - r) / 2 so every
  site (including site 0) has total mask probability r across the two homologues; inside a stretch that homologue's
  allele at every site is an independent draw from the cohort's ALT allele frequency there (the other homologue is
  untouched). The mask marks the cells with a stretch on either homologue.

Every sample draws from its own stream (simulation.injected_outliers, the contig seed and the sample's index in the
call), and the law is that of the samples passed. The whole analysed cohort is therefore injected in one call (as
simulation/source.py does): a call on a slice would restart the indices and use the slice's law. A rate of zero draws
nothing (the clean simulation is unchanged).
Truth keeps the original alleles (ancestry), the replaced ones and the mask (simulation.truth.ContigTruth).
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
from numpy.typing import NDArray

from ..core.random import stream

PATTERNS = ("uniform", "heterogeneous", "clustered", "misspecified", "stretch")
RUN_SITES = 5  # the clustered pattern's run length (sites)
STRETCH_SITES = 200  # the stretch pattern's mean run length (sites): one discovery block
HETEROGENEOUS_SHARE = 10  # one sample in this many is at ten times the low rate
HETEROGENEOUS_FACTOR = 10.0
HETEROGENEOUS_DIVISOR = 1.9  # r_low = r / 1.9: mean (9 r_low + 10 r_low) / 10 = r when exactly a tenth is heavy


def _heavy(sample_id: str) -> bool:
    """The heterogeneous pattern's tenth: a stable hash of the sample id."""
    digest = hashlib.sha256(f"injected-outliers/{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % HETEROGENEOUS_SHARE == 0


def ordered_law(hap0: NDArray[np.int8], hap1: NDArray[np.int8]) -> NDArray[np.float64]:
    """float64 [L, 4]: the cumulative ordered cohort law over (0, 0), (0, 1), (1, 0), (1, 1) at every site."""
    samples, sites = hap0.shape
    c0 = np.zeros(sites, dtype=np.int64)
    c1 = np.zeros(sites, dtype=np.int64)
    if samples and sites:
        # Accumulate in bounded contiguous row slabs to avoid allocating 3x int64[N, L] while staying overflow-free.
        narrow = (
            hap0.dtype.itemsize == 1
            and hap1.dtype.itemsize == 1
            and np.can_cast(hap0.dtype, np.int16)
            and np.can_cast(hap1.dtype, np.int16)
        )
        sum_dtype = np.int16 if narrow else np.int64
        step = max(1, min(samples, (1 << 22) // sites))
        for start in range(0, samples, step):
            stop = min(samples, start + step)
            dosage = np.add(hap0[start:stop], hap1[start:stop], dtype=sum_dtype)
            c0 += np.count_nonzero(dosage == 0, axis=0)
            c1 += np.count_nonzero(dosage == 1, axis=0)
    n = max(samples, 1)
    q0 = c0 / n
    q1 = c1 / n
    return np.stack((q0, q0 + q1 / 2.0, q0 + q1, np.ones_like(q0)), axis=1)


def inject(
    hap0: NDArray[np.int8],
    hap1: NDArray[np.int8],
    rate: float,
    pattern: str,
    seed: int,
    sample_ids: tuple[str, ...],
) -> tuple[NDArray[np.int8], NDArray[np.int8], NDArray[np.bool_]]:
    """(replaced hap0, replaced hap1, mask bool [N, L]) of the analysed samples' haplotypes int8 [N, L]."""
    if pattern not in PATTERNS:
        raise ValueError(f"unknown injected-outlier pattern {pattern!r}")
    if pattern == "heterogeneous" and rate * HETEROGENEOUS_FACTOR / HETEROGENEOUS_DIVISOR > 1.0:
        raise ValueError("heterogeneous injected outliers need rate <= 0.19 (heavy samples at 10 r / 1.9)")
    out0, out1 = hap0.copy(), hap1.copy()
    samples, sites = hap0.shape
    mask = np.zeros((samples, sites), dtype=np.bool_)
    if rate <= 0 or sites == 0:
        return out0, out1, mask
    law = ordered_law(hap0, hap1) if pattern != "stretch" else None
    low = rate / HETEROGENEOUS_DIVISOR
    alt_frequency = (
        (hap0.sum(axis=0, dtype=np.int64) + hap1.sum(axis=0, dtype=np.int64)) / max(2 * samples, 1)
        if pattern == "stretch"
        else None
    )
    for n in range(samples):
        rng = stream("simulation.injected_outliers", seed=seed, index=n)
        if pattern == "stretch":
            if rate >= 1.0:
                for out in (out0, out1):
                    out[n, :] = (rng.random(sites) < alt_frequency).astype(np.int8)
                mask[n, :] = True
                continue
            # Stationary discrete Boolean model: Poisson(hazard) residual stretches at site 0 plus
            # Poisson(hazard / STRETCH_SITES) new starts per subsequent site, with Geometric(1 / STRETCH_SITES)
            # lengths. Per-homologue uncovered probability is exp(-hazard) = sqrt(1 - rate) at every site,
            # so P(mask[n, s]) = 1 - exp(-2 * hazard) = rate uniformly (including site 0).
            hazard = -0.5 * math.log1p(-rate)
            start_rate = hazard / STRETCH_SITES
            for out in (out0, out1):  # the two homologues independently, in this fixed order
                hit = np.zeros(sites, dtype=np.bool_)
                k0 = int(rng.poisson(hazard))
                if k0:
                    max_res = int(rng.geometric(1.0 / STRETCH_SITES, size=k0).max())
                    hit[: min(sites, max_res)] = True
                if sites > 1:
                    counts = rng.poisson(start_rate, size=sites - 1)
                    if counts.any():
                        starts = np.repeat(np.arange(1, sites, dtype=np.int64), counts)
                        lengths = rng.geometric(1.0 / STRETCH_SITES, size=len(starts))
                        for s, length in zip(starts.tolist(), lengths.tolist(), strict=True):
                            hit[s : min(sites, s + length)] = True
                at = np.flatnonzero(hit)
                if len(at):
                    out[n, at] = (rng.random(len(at)) < alt_frequency[at]).astype(np.int8)
                    mask[n, at] = True
            continue
        if pattern == "clustered":
            starts = np.flatnonzero(rng.random(sites) < rate / RUN_SITES)
            hit = np.zeros(sites, dtype=np.bool_)
            for s in starts:
                hit[s : s + RUN_SITES] = True
        else:
            r = rate
            if pattern == "heterogeneous":
                r = low * (HETEROGENEOUS_FACTOR if _heavy(sample_ids[n]) else 1.0)
            hit = rng.random(sites) < r
        at = np.flatnonzero(hit)
        u = rng.random(len(at))
        state = (u[:, None] >= law[at, :3]).sum(axis=1)  # 0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (1, 1)
        if pattern == "misspecified":
            forced = rng.random(len(at)) < 0.5
            state = np.where(forced, 1 + (rng.random(len(at)) < 0.5), state)
        out0[n, at] = (state >= 2).astype(np.int8)
        out1[n, at] = ((state == 1) | (state == 3)).astype(np.int8)
        mask[n, at] = True
    return out0, out1, mask
