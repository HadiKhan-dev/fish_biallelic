"""Perturb emitting genotypes before sampling and report mixed REF/ALT counts."""

import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from hashlib import sha256
from numbers import Integral, Real

import numpy as np

# A library factor can lower any rate. Cap only the increase, so an
# explicitly high systematic rate can never be reduced by a factor above one.
LIBRARY_ERROR_RATE_LIMIT = 0.25
_CLUSTER = 5  # consecutive marker sites for each clustered replacement
_TRACT = 200  # mean length of a geometric tract on one replaced homologue
_PATTERNS = ("uniform", "heterogeneous", "clustered", "misspecified", "stretch")


def scaled_error(rate, factor):
    """Apply one library's error multiplier to a scalar or vector of rates."""
    return np.minimum(rate * factor, np.maximum(rate, LIBRARY_ERROR_RATE_LIMIT))


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def validate_outliers(rate, pattern, allele_misread):
    """Validate the two distinct, pre-sampling perturbations of read alleles."""
    if not _finite(rate) or not 0 <= rate < .5:
        raise ValueError("injected_outlier_rate must be in [0, 0.5)")
    if pattern not in _PATTERNS:
        raise ValueError(f"unknown injected_outlier_pattern {pattern!r}")
    if pattern == "heterogeneous" and rate > .19:
        raise ValueError("heterogeneous injected_outlier_rate must be at most 0.19")
    if not _finite(allele_misread) or not 0 <= allele_misread < .5:
        raise ValueError("allele_misread must be in [0, 0.5)")


def misread(pair, mask, rate, rng):
    """Flip the recipient's own emitting alleles [site, copy], protecting injected cells."""
    if not rate:
        return pair
    flip = rng.random(pair.shape) < rate
    if mask is not None:
        flip[mask] = False
    return pair ^ flip


def _tracts(sites, hazard, rng):
    """Positions under stationary Poisson coverage of one homologue."""
    # Lengths are memoryless, so residual tracts at the left edge have the
    # same law as new ones. Conditional on their Poisson total, later starts
    # are iid uniform, including coincident and overlapping tracts.
    left = rng.poisson(hazard)
    later = rng.poisson(hazard * (sites - 1) / _TRACT)
    starts = np.zeros(left + later, dtype=np.int64)
    if later:
        starts[left:] = rng.integers(1, sites, size=later)
    ends = starts + rng.geometric(1 / _TRACT, len(starts))
    stop = np.zeros(sites, dtype=np.int64)
    np.maximum.at(stop, starts, ends)
    return np.flatnonzero(np.maximum.accumulate(stop) > np.arange(sites))


def inject(alleles, rate, pattern, samples, contig, rng):
    """Redraw from all observed individuals before sampling or splitting samples.

    Binary int8 alleles have axes (observed individual, site, copy). Return
    the emitting alleles and a boolean cell mask including coincident draws.
    At zero rate the input is returned unchanged with no mask or draws.
    """
    validate_outliers(rate, pattern, 0)
    if not rate:
        return alleles, None
    n, sites, _ = alleles.shape
    result = alleles.copy()
    mask = np.zeros((n, sites), dtype=bool)
    if not sites or not n:
        return result, mask
    copies = alleles.sum(axis=(0, 2), dtype=np.int64)
    if pattern == "stretch":
        # The probability both homologues are uncovered is exp(-2 hazard).
        hazard = -.5 * math.log1p(-rate)
        frequency = copies / (2 * n)
    else:
        # Ordered genotype shares are (q0, q1/2, q1/2, q2). Count homozygotes
        # directly in int64, without a second cohort-sized dosage array.
        hom_alt = np.einsum("ij,ij->j", alleles[:, :, 0], alleles[:, :, 1], dtype=np.int64)
        hom_ref = n - copies + hom_alt
    for i, sample in enumerate(samples):
        draw = rng("inject", contig, sample)
        if pattern == "stretch":
            for copy in (0, 1):
                chosen = _tracts(sites, hazard, draw)
                result[i, chosen, copy] = draw.random(len(chosen)) < frequency[chosen]
                mask[i, chosen] = True
            continue
        if pattern == "clustered":
            starts = draw.random(sites) < rate / _CLUSTER
            mask[i] = np.convolve(starts, np.ones(_CLUSTER, np.int8))[:sites] > 0
        else:
            chance = rate
            if pattern == "heterogeneous":
                # Heavy membership is stable across chromosomes and replicates.
                key = sha256(f"injected-outliers/{sample}".encode()).digest()
                heavy = int.from_bytes(key[:8], "little") % 10 == 0
                chance = rate * (10 if heavy else 1) / 1.9
            mask[i] = draw.random(sites) < chance
        chosen = np.flatnonzero(mask[i])
        # Each rank represents one unordered genotype. The low bit of the
        # same draw independently chooses the order of a heterozygote.
        ticket = draw.integers(2 * n, size=len(chosen))
        rank = ticket // 2
        alt = rank >= n - hom_alt[chosen]
        het = (rank >= hom_ref[chosen]) & ~alt
        if pattern == "misspecified":
            het |= draw.random(len(chosen)) < .5
        first = np.where(het, ticket & 1, alt)
        result[i, chosen, 0] = first
        result[i, chosen, 1] = first ^ het
    return result, mask


def _regions(records):
    """Group disjoint half-open bp intervals once, before contig dispatch."""
    if not isinstance(records, (list, tuple)):
        raise ValueError("expected a list of artefact regions")
    grouped = {}
    for row in records:
        if isinstance(row, dict) and row.keys() == {"contig", "start", "end", "factor"}:
            contig, start, end, factor = row["contig"], row["start"], row["end"], row["factor"]
        elif isinstance(row, (list, tuple)) and len(row) == 4:
            contig, start, end, factor = row
        else:
            raise ValueError("artefact regions need contig, start, end and factor")
        if (not isinstance(contig, str) or not contig
                or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in (start, end))
                or not 0 <= start < end <= np.iinfo(np.int64).max or not _finite(factor) or factor < 0):
            raise ValueError("invalid artefact region or miss factor")
        grouped.setdefault(contig, []).append((start, end, factor))
    for rows in grouped.values():
        rows.sort()
        if any(a[1] > b[0] for a, b in zip(rows, rows[1:], strict=False)):
            raise ValueError("artefact regions on a contig must not overlap")
    return grouped


class Artefacts:
    """Optional reference-block caller. Explicit keys override the preset.

    Heterozygote balance dispersion applies to independent diploid emitters
    at their own depth before mixing. Only the read sampler uses that value.
    """

    def __init__(self, **options):
        preset = options.pop("preset", "")
        if preset not in ("", "reference_blocks"):
            raise ValueError("unknown artefact preset")
        self.enabled = options.pop("enabled", bool(preset))
        if not isinstance(self.enabled, bool):
            raise ValueError("artefact enabled must be boolean")
        self._regions = _regions(options.pop("regions", ()))
        # Probabilities except for the mean geometric length in sites, the
        # library CV and the relative width of a depth band.
        p = dict(hard_sites=.01, hard_miss=.9, stretch_cover=.03, stretch_sites=6., stretch_miss=.8,
                 miss=.012, miss_sample_cv=.5, hom_alt_miss_factor=.02, block_band=.5,
                 balance_dispersion=.05, systematic_sites=.03, systematic_lo=.1, systematic_hi=.4)
        for name, value in options.items():
            if name not in p or not _finite(value) or value < 0:
                raise ValueError(f"unknown or invalid artefact option {name!r}")
            if name not in ("stretch_sites", "miss_sample_cv", "block_band") and value > 1:
                raise ValueError(f"artefact {name} must be a probability")
            p[name] = float(value)
        if p["systematic_lo"] > p["systematic_hi"]:
            raise ValueError("systematic_lo must not exceed systematic_hi")
        if p["balance_dispersion"] >= 1:
            raise ValueError("balance_dispersion must be in [0, 1)")
        if p["block_band"] <= 0:
            raise ValueError("block_band must be positive")
        length, cover = p["stretch_sites"], p["stretch_cover"]
        if length < 1 or cover >= 1 or cover > length / (length + 1):
            raise ValueError("stretch_sites and geometric gap mean must each be at least one")
        self.balance_dispersion = p["balance_dispersion"] if self.enabled else 0.
        self._p = p

    def prepare(self, contig, bp, rng):
        """Share hard sites, systematic errors and regional factors across rows."""
        p = self._p
        if not self.enabled:
            return _Calls(p, contig)
        factor = 1.
        rows = self._regions.get(contig)
        if rows:
            starts, ends, scales = zip(*rows, strict=True)
            i = np.searchsorted(np.asarray(starts, np.int64), bp, side="right") - 1
            inside = (i >= 0) & (bp < np.asarray(ends, np.int64)[i])
            factor = np.where(inside, np.asarray(scales, np.float64)[i], 1.)
        hard = rng("calls", "hard", contig).random(len(bp)) < p["hard_sites"]
        risk = hard * np.minimum(1., p["hard_miss"] * factor)
        systematic = rng("calls", "systematic", contig).random(len(bp)) < p["systematic_sites"]
        ids = np.flatnonzero(systematic)
        rates = rng("calls", "rates", contig).uniform(p["systematic_lo"], p["systematic_hi"], len(ids))
        return _Calls(p, contig, systematic, ids, rates, risk, factor)


def _stretches(sites, cover, mean, rng):
    """Alternating geometric gaps and stretches. Site zero lies in a gap."""
    gap = min(1., cover / (mean * (1 - cover)))
    changes = np.zeros(sites, dtype=np.uint8)
    if not gap:
        return changes
    offset = 0
    while offset + 1 < sites:
        # Each batch depends on the last end. Draw the expected remaining
        # cycles, then continue until the chromosome censors a cycle.
        count = max(1, math.ceil((sites - offset) * cover / mean))
        waits = rng.geometric([gap, 1 / mean], size=(count, 2))
        # Geometric draws beyond int64 can be negative. Censor those too.
        waits[(waits < 1) | (waits > sites)] = sites
        edges = offset + waits.cumsum()
        changes[edges[edges < sites]] = 1
        offset = int(edges[-1])
    return np.bitwise_xor.accumulate(changes)


def _report(ad, missed, width):
    """Only adjacent misses in one log-depth band share their minimum depth."""
    rows = np.flatnonzero(missed)
    if not len(rows):
        return
    depth = ad[rows, 0] + ad[rows, 1]
    # Narrower bands cannot join distinct positive integer depths. Avoid
    # computing band indices too large to represent in that case.
    if width >= 1 / max(1, int(depth.max())):
        x = np.log(np.maximum(depth, 1)) / math.log1p(width)
        band = np.floor(x)
        # At an exact power, the ratio of two rounded logs can fall
        # below its integer. Resolve only close boundaries in decimal.
        nearest = np.rint(x)
        near = (depth > 1) & (np.abs(x - nearest) <= 8 * np.finfo(float).eps * np.maximum(1., x))
        if near.any():
            with localcontext() as ctx:
                ctx.prec = 50
                base = 1 + Decimal(str(width))
                for j in np.flatnonzero(near):
                    k = int(nearest[j])
                    band[j] = k if int(depth[j]) >= base ** k else k - 1
        band[depth == 0] = -1
        breaks = (rows[1:] != rows[:-1] + 1) | (band[1:] != band[:-1])
        starts = np.r_[0, np.flatnonzero(breaks) + 1]
        depth = np.repeat(np.minimum.reduceat(depth, starts), np.diff(starts, append=len(rows)))
    ad[rows, 0] = depth
    ad[rows, 1] = 0


@dataclass
class _Calls:
    options: dict
    contig: str
    systematic: np.ndarray | None = None
    ids: np.ndarray | None = None
    rates: np.ndarray | None = None
    hard: np.ndarray | None = None
    factor: float | np.ndarray = 1.

    def apply(self, ad, pair, present, sample, error_factor, rng):
        """Modify mixed int64 AD[site, REF/ALT] in place. Return missed cells.

        Use the observed individual's pair[site, copy] after any injection
        and before own-read misreads. An absent copy cannot cause a miss.
        """
        if self.systematic is None:
            return None
        p, idx = self.options, self.ids
        if len(idx):
            rates = self.rates if error_factor is None else scaled_error(self.rates, error_factor)
            moves = rng("calls", "convert", self.contig, sample).binomial(ad[idx, 0], rates)
            ad[idx, 0] -= moves
            ad[idx, 1] += moves
        # The baseline propensity is a genome-wide mean-one lognormal.
        cv = p["miss_sample_cv"]
        baseline = p["miss"]
        if cv and baseline:
            variance = math.log1p(cv * cv)
            if not math.isfinite(variance):
                variance = 2 * math.log(cv)
            baseline *= rng("calls", "propensity", sample).lognormal(-variance / 2, math.sqrt(variance))
        # Union of independent causes. Clip each regional risk before
        # combining, and scale the final probability for all-ALT cells.
        with np.errstate(over="ignore"):
            probability = self.hard + (1 - self.hard) * np.minimum(1., baseline * self.factor)
        if p["stretch_cover"] and p["stretch_miss"]:
            on = _stretches(len(ad), p["stretch_cover"], p["stretch_sites"],
                            rng("calls", "stretch", self.contig, sample))
            probability += (1 - probability) * on * np.minimum(1., p["stretch_miss"] * self.factor)
        if present is None:
            variant = pair.any(axis=1)
            all_alt = pair.all(axis=1)
        else:
            variant = (pair & present).any(axis=1)
            all_alt = (pair | ~present).all(axis=1)
        probability[all_alt] *= p["hom_alt_miss_factor"]
        missed = variant & (rng("calls", "miss", self.contig, sample).random(len(ad)) < probability)
        _report(ad, missed, p["block_band"])
        return missed
