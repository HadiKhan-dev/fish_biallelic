"""Generating controls and latent library effects, kept private from inference."""

import math
from dataclasses import dataclass, fields
from numbers import Real

import numpy as np

from ._arrays import marker_positions
from .artefacts import validate_outliers
from .cohorts import fraction_count

# Bounds of the filtered long-read length and per-read Phred laws.
LONG_READ_MIN_BP = 500
READ_QUALITY_MIN = 5.0
READ_QUALITY_MAX = 50.0
# Maximum realized fractions in an affected library. Donor DNA can
# replace an entire sample, whereas exogenous reads remain a minority.
_DUPLICATE_LIMIT = 0.9
_EXOGENOUS_LIMIT = 0.45


def preset(name):
    """Fresh named settings. Merge explicit options into each section last."""
    result = dict(reads={}, artefacts={}, structure={}, qc={})
    if not name:
        return result
    if name not in ("short_read_cohort", "long_read_cohort", "realistic", "realistic_long_reads"):
        raise ValueError(f"unknown read preset {name!r}")
    long = name in ("long_read_cohort", "realistic_long_reads")
    # Whole molecules supply their own allelic balance.
    result["artefacts"]["balance_dispersion"] = 0.0
    reads = result["reads"]
    if long:
        reads.update(
            read_length_bp=0, long_read_mean_bp=3000., long_read_length_sigma=0.9,
            read_quality_mean=22., read_quality_sd=4., substitution_share=0.12,
            context_sites=0.2, context_factor=20., context_convert=0.,
            reference_bias=0.0005, reference_bias_power=2., reference_bias_window_bp=200,
            reference_pull=0.007, foreign_read_share=0.01, depth_cv=0.3,
            site_depth_cv=0.15, region_depth_cv=0.15, region_depth_window_bp=12000,
        )
    else:
        reads.update(read_length_bp=150, fragment_mean_bp=375., fragment_sd_bp=150.,
                     reference_bias_power=2., region_depth_window_bp=4000)
        if name == "short_read_cohort":
            reads.update(
                depth_cv=0.21, error_rate=0.0035, reference_bias=0.07, dropout_fraction=0.,
                site_depth_cv=0.1, site_depth_window_bp=4500, site_loss_fraction=0.42,
                site_loss_fine_fraction=0.1, site_loss_fine_window_bp=300,
                region_depth_cv=0.27, count_dispersion=0.,
            )
        else:
            reads.update(error_rate=2e-5, depth_cv=0.3, reference_bias=0.02, region_depth_cv=0.08)
    if name in ("realistic", "realistic_long_reads"):
        reads.update(site_depth_cv=0.05, site_depth_window_bp=1000, site_loss_fraction=0.30,
                     site_loss_fine_fraction=0.15 if long else 0.05, site_loss_fine_window_bp=300)
        result["artefacts"].update(
            enabled=True, hard_sites=0.0012 if long else 0.002, stretch_cover=0.0036 if long else 0.006,
            miss=0.00144 if long else 0.0024, systematic_sites=0.06, systematic_lo=0.03, systematic_hi=0.15,
        )
        result["structure"]["enabled"] = True
        if not long:
            result["structure"].update(collapsed_fraction=0.055, collapsed_mean_bp=5000.,
                                       collapsed_psv_share=0.02, collapsed_carrier_frequency=0.8)
        result["qc"].update(site_filter="on", sample_filter="on")
    return result


@dataclass(frozen=True)
class ReadModel:
    """Generating model for one geometry. Depth is supplied separately.

    A positive mate length selects paired fragments, a positive long-read
    mean selects contiguous reads, and two zeros select independent sites.
    Lengths are bp, qualities are Phred, fractions and rates are per trial.
    Zero error_rate is allowed for noiseless short-read controls.
    """

    error_rate: float = 0.02
    depth_cv: float = 0.
    heterozygote_alt_probability: float = 0.5
    dropout_fraction: float = 0.
    read_length_bp: int = 0
    fragment_mean_bp: float = 375.
    fragment_sd_bp: float = 150.
    site_depth_cv: float = 0.
    site_depth_window_bp: int = 0
    count_dispersion: float = 0.
    site_loss_fraction: float = 0.
    region_depth_cv: float = 0.
    region_depth_window_bp: int = 0
    site_loss_fine_fraction: float = 0.
    site_loss_fine_window_bp: int = 0
    long_read_mean_bp: float = 0.
    long_read_length_sigma: float = 0.9
    read_quality_mean: float = 20.
    read_quality_sd: float = 4.
    substitution_share: float = 0.35
    context_sites: float = 0.
    context_factor: float = 10.
    context_convert: float = 0.5
    reference_bias: float = 0.
    reference_bias_window_bp: int = 0
    reference_bias_power: float = 1.
    reference_pull: float = 0.
    foreign_read_share: float = 0.
    contamination_share: float = 0.
    contamination_sample_fraction: float = 1.
    contamination_samples: tuple[str, ...] = ()
    contamination_shares: tuple[float, ...] = ()
    contamination_donors: tuple[str, ...] = ()
    duplicate_rate: float = 0.
    library_error_sigma: float = 0.
    chimera_share: float = 0.
    chimera_min_segment_bp: int = 500
    chimera_mismap_share: float = 0.
    exogenous_read_share: float = 0.
    exogenous_sample_fraction: float = 1.
    exogenous_window_fraction: float = 0.03
    exogenous_window_bp: int = 500
    exogenous_alt_probability: float = 0.2
    injected_outlier_rate: float = 0.
    injected_outlier_pattern: str = "uniform"
    allele_misread: float = 0.
    uncalled_base_probability: float = 0.

    def __post_init__(self):
        for field in fields(self):
            if field.type not in (float, int):
                continue
            x = getattr(self, field.name)
            if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or x < 0:
                raise ValueError(f"{field.name} must be finite and nonnegative")
            if field.type is int and (int(x) != x or x > np.iinfo(np.int64).max):
                raise ValueError(f"{field.name} must be an integer bp length")
            object.__setattr__(self, field.name, field.type(x))
        for name in ("uncalled_base_probability", "substitution_share", "context_sites", "context_convert",
                     "reference_pull", "contamination_share", "contamination_sample_fraction", "chimera_mismap_share",
                     "exogenous_sample_fraction", "exogenous_window_fraction", "exogenous_alt_probability"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("dropout_fraction", "site_loss_fraction", "site_loss_fine_fraction",
                     "foreign_read_share", "chimera_share"):
            if getattr(self, name) >= 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if self.error_rate >= 0.5 or self.exogenous_read_share >= 0.5:
            raise ValueError("error_rate and exogenous_read_share must each be below 0.5")
        if self.library_error_sigma > 3:
            raise ValueError("library_error_sigma must be in [0, 3]")
        if self.site_loss_fine_fraction and not self.site_loss_fine_window_bp:
            raise ValueError("site_loss_fine_fraction needs positive site_loss_fine_window_bp")
        if self.region_depth_cv and not self.region_depth_window_bp:
            raise ValueError("region_depth_cv needs positive region_depth_window_bp")
        if self.exogenous_read_share and not (self.exogenous_window_fraction and self.exogenous_window_bp):
            raise ValueError("exogenous_read_share needs positive exogenous_window_fraction and exogenous_window_bp")

        paired, long = self.read_length_bp > 0, self.long_read_mean_bp > 0
        if paired and long:
            raise ValueError("choose either read_length_bp or long_read_mean_bp for each library")
        if not 0 < self.heterozygote_alt_probability < 1:
            raise ValueError("heterozygote_alt_probability must be in (0, 1)")
        if (paired or long) and self.heterozygote_alt_probability != 0.5:
            raise ValueError("molecules require heterozygote_alt_probability of 0.5")
        if paired and not self.fragment_mean_bp:
            raise ValueError("paired reads require positive fragment_mean_bp")
        if long and self.long_read_mean_bp < LONG_READ_MIN_BP:
            raise ValueError(f"long_read_mean_bp must be at least {LONG_READ_MIN_BP}")
        if long and self.uncalled_base_probability:
            raise ValueError("uncalled_base_probability does not apply to long reads")
        if not READ_QUALITY_MIN <= self.read_quality_mean <= READ_QUALITY_MAX:
            raise ValueError("read_quality_mean must be between 5 and 50 Phred")
        if self.duplicate_rate >= _DUPLICATE_LIMIT or self.duplicate_rate and not paired:
            raise ValueError("duplicate_rate must be below 0.9 and needs paired reads")
        if self.chimera_share and not long:
            raise ValueError("chimera_share needs long reads")
        if not (paired or long) and (self.reference_bias or self.foreign_read_share):
            raise ValueError("reference_bias and foreign_read_share require molecules")
        if not self.reference_bias_power:
            raise ValueError("reference_bias_power must be positive")
        if paired and self.reference_bias_window_bp:
            raise ValueError("paired reads use each mate for bias, omit reference_bias_window_bp")
        if long and self.reference_bias and not self.reference_bias_window_bp:
            raise ValueError("long-read bias needs positive reference_bias_window_bp")
        validate_outliers(self.injected_outlier_rate, self.injected_outlier_pattern, self.allele_misread)
        self._contamination()

    def _contamination(self):
        for field in ("contamination_samples", "contamination_donors", "contamination_shares"):
            value = getattr(self, field)
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{field} needs a list")
            object.__setattr__(self, field, tuple(value))
        samples, donors, shares = self.contamination_samples, self.contamination_donors, self.contamination_shares
        if len(samples) != len(shares) or donors and len(donors) != len(samples):
            raise ValueError("list one value per contamination_samples entry in contamination_shares and any donors")
        if any(not isinstance(s, str) or not s for s in samples + donors):
            raise ValueError("contamination_samples and contamination_donors need nonempty identifiers")
        if len(set(samples)) != len(samples):
            raise ValueError("contamination_samples must not repeat a sample")
        if any(recipient == donor for recipient, donor in zip(samples, donors, strict=False)):
            raise ValueError("a sample cannot be its own donor")
        if any(isinstance(s, bool) or not isinstance(s, Real) or not 0 < s <= 1 for s in shares):
            raise ValueError("contamination_shares must be in (0, 1]")
        if samples and self.contamination_share:
            raise ValueError("set either contamination_samples or contamination_share")
        object.__setattr__(self, "contamination_shares", tuple(map(float, shares)))


def random_words(keys, generator):
    """One uint64 draw per physical coordinate, independent of occupancy.

    The coordinate indexes a SplitMix64 sequence with a fresh random
    origin. Vectorize the integer permutation over just the occupied
    coordinates so even a large internal gap costs no work or memory.
    """
    state = np.asarray(keys, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    state += generator.integers(2**64, dtype=np.uint64)
    state ^= state >> np.uint64(30)
    state *= np.uint64(0xBF58476D1CE4E5B9)
    state ^= state >> np.uint64(27)
    state *= np.uint64(0x94D049BB133111EB)
    state ^= state >> np.uint64(31)
    return state


def uniform(keys, generator):
    """Convert coordinate-indexed words to uniforms on the open unit interval."""
    state = random_words(keys, generator)
    # Midpoints exclude zero. The highest midpoint rounds up in binary64.
    u = ((state >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0**-53
    return np.minimum(u, np.nextafter(1., 0.))


def _windows(bp, width):
    """Keep each occupied physical window once and point its markers to it."""
    if not width or not len(bp):
        return bp, slice(None)
    keys = bp // width
    first = np.empty(len(bp), dtype=bool)
    first[0] = True
    first[1:] = keys[1:] != keys[:-1]
    return keys[first], first.cumsum() - 1


def _lognormal(variance, keys, generator):
    # Box-Muller with independent radii and angles at each physical key.
    radius = np.sqrt(-2 * variance * np.log(uniform(keys, generator)))
    return np.exp(radius * np.cos(math.tau * uniform(keys, generator)) - 0.5 * variance)


def _retention(fraction, keys, generator):
    hit = uniform(keys, generator) < fraction
    return np.where(hit, uniform(keys, generator), 1.)


def _log_variance(cv):
    # CV^2 = exp(sigma^2) - 1. Use hypot for large CVs to avoid overflow.
    return math.log1p(cv * cv) if cv < 1 else 2 * math.log(math.hypot(1., cv))


@dataclass(frozen=True)
class Libraries:
    """Genome-wide vectors in observed sample order. An absent donor is -1."""

    depth_factor: np.ndarray
    error_factor: np.ndarray
    share: np.ndarray
    donor: np.ndarray
    duplicate: np.ndarray
    exogenous: np.ndarray


def _donor_order(samples):
    """Yield row indices in identifier order in linear work per UTF-8 byte."""
    root = {}
    for i, name in enumerate(samples):
        node = root
        for byte in name.encode():
            node = node.setdefault(byte, {})
        node[-1] = i  # A name precedes all its proper extensions.
    stack = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, int):
            yield node
        else:
            # At most 256 byte values plus the terminal, regardless of N.
            stack.extend(node[b] for b in sorted(node, reverse=True))


def _affected(keys, generator, fraction, scale, limit):
    affected = uniform(keys, generator) < fraction
    level = -scale * np.log(uniform(keys, generator))
    return np.where(affected, np.minimum(limit, level), 0.)


def libraries(model, samples, extra_donors, rng) -> Libraries:
    """Realize one experiment's sample effects independently of contig order.

    Supply private IDs and a fresh-generator function rng(*key). Return one
    entry per sequenced sample. Explicit donors index samples + extra_donors.
    Random donors are other sequenced samples, selected in stable ID order.
    Cost is linear in the input IDs. Invalid contamination IDs raise ValueError.
    """
    n = len(samples)
    all_ids = (*samples, *extra_donors)
    rows = {name: i for i, name in enumerate(all_ids)}
    if len(rows) != len(all_ids):
        raise ValueError("sample IDs and extra donor IDs must be distinct")
    depth, error = np.ones(n), np.ones(n)
    share, duplicate, external = np.zeros(n), np.zeros(n), np.zeros(n)
    donor = np.full(n, -1, dtype=np.int64)

    # Index all stochastic effects by the private sample once. Each named
    # effect then draws over this axis independently of the other settings.
    if n and (model.depth_cv or model.library_error_sigma or model.duplicate_rate
              or model.contamination_share or model.exogenous_read_share):
        keys = np.fromiter((rng("library", s).bit_generator.random_raw() for s in samples),
                           dtype=np.uint64, count=n)
        if model.depth_cv:
            depth = _lognormal(_log_variance(model.depth_cv), keys, rng("depth"))
            depth /= math.fsum(depth) / n
        if model.library_error_sigma:
            error = _lognormal(model.library_error_sigma**2, keys, rng("library_error"))
        if model.duplicate_rate:
            duplicate = np.minimum(_DUPLICATE_LIMIT, -model.duplicate_rate * np.log(uniform(keys, rng("duplicate"))))
        if model.exogenous_read_share:
            external = _affected(keys, rng("exogenous_level"), model.exogenous_sample_fraction,
                                 model.exogenous_read_share, _EXOGENOUS_LIMIT)
        if model.contamination_share:
            share = _affected(keys, rng("contamination"), model.contamination_sample_fraction,
                              model.contamination_share, 1.)

    for i, sample in enumerate(model.contamination_samples):
        if sample not in rows or rows[sample] >= n:
            raise ValueError(f"unknown sequenced contamination recipient {sample!r}")
        row = rows[sample]
        share[row] = model.contamination_shares[i]
        if model.contamination_donors:
            name = model.contamination_donors[i]
            if name not in rows:
                raise ValueError(f"unknown contamination donor {name!r}")
            donor[row] = rows[name]
    # Validate the donor pool against the design, independently of which
    # libraries happened to be selected on this draw.
    random_donors = not model.contamination_donors and (
        bool(model.contamination_samples) or model.contamination_share > 0 and model.contamination_sample_fraction > 0)
    if random_donors and n < 2:
        raise ValueError("random donors need at least two sequenced samples")
    if random_donors and np.any(share):
        order = np.fromiter(_donor_order(samples), dtype=np.int64, count=n)
        rank = np.flatnonzero(share[order])
        # The full, fixed-size draw also keeps each donor choice stable
        # when an unrelated recipient changes contamination status.
        pick = rng("donors").integers(n - 1, size=n)[rank]
        donor[order[rank]] = order[pick + (pick >= rank)]
    return Libraries(depth, error, share, donor, duplicate, external)


@dataclass(frozen=True)
class Shared:
    """Contig-wide [site] effects. A -1 allele marks an inactive mechanism."""

    site: np.ndarray
    context_allele: np.ndarray
    context_strength: np.ndarray
    exogenous: np.ndarray
    _model: ReadModel
    _contig: str
    _rng: object
    _regions: tuple | None

    def regional(self, sample):
        """Site effects times one independent lognormal per sample-window."""
        if self._regions is None:
            return self.site.copy()
        keys, index = self._regions
        g = self._rng("region", self._contig, sample)
        return self.site * _lognormal(_log_variance(self._model.region_depth_cv), keys, g)[index]

    def target(self, sample, generator, *, with_envelope=False, regional=None):
        """Return multipliers of unimpaired sample depth, including dropout.

        Optionally return (masked, pre_mask) for chimeric read placement.
        Both arrays then include compensation and share the same regional
        and dispersion draws. Treat them as read-only as they may coincide.
        """
        target = self.regional(sample) if regional is None else regional.copy()
        n = len(target)
        alpha = self._model.count_dispersion
        if n and alpha:
            # Gamma with mean one and variance alpha gives mixed Poisson
            # variance mu + alpha * mu**2 conditional on regional depth.
            target *= generator.gamma(1 / alpha, alpha, size=n)
        # Match decimal design fractions at integer boundaries, e.g. 29
        # markers out of 100, always retaining at least one if available.
        width = min(n - 1, fraction_count(n, self._model.dropout_fraction) if self._model.dropout_fraction else 0)
        unmasked = target
        if width > 0:
            target *= n / (n - width)
            if with_envelope:
                unmasked = target.copy()
            # The tract has its own draw even when dispersion is enabled.
            start = self._rng("dropout", self._contig, sample).integers(n - width + 1)
            target[start:start + width] = 0.
        return (target, unmasked) if with_envelope else target


def shared(model, bp, contig, rng) -> Shared:
    """Draw O(L) shared effects for L ordered 1-based markers, including L=0.

    Physical windows start at multiples of their width. The two loss
    scales independently retain uniform fractions in impaired windows,
    so the mean shared multiplier is (1 - coarse/2) * (1 - fine/2).
    rng(*key) must return a fresh generator for the same experiment.
    """
    bp = marker_positions(bp) if len(bp) else np.empty(0, dtype=np.int64)
    n = len(bp)
    site = np.ones(n)
    if model.site_depth_cv or model.site_loss_fraction:
        keys, index = _windows(bp, model.site_depth_window_bp)
        if model.site_depth_cv:
            site = _lognormal(_log_variance(model.site_depth_cv), keys, rng("site_depth", contig))[index]
        if model.site_loss_fraction:
            site *= _retention(model.site_loss_fraction, keys, rng("site_loss", contig))[index]
    if model.site_loss_fine_fraction:
        keys, index = _windows(bp, model.site_loss_fine_window_bp)
        site *= _retention(model.site_loss_fine_fraction, keys, rng("fine_loss", contig))[index]
    regions = _windows(bp, model.region_depth_window_bp) if model.region_depth_cv else None

    context = np.full(n, -1, dtype=np.int8)
    strength = np.zeros(n)
    if model.long_read_mean_bp:
        g = rng("context", contig)
        active = uniform(bp, g) < model.context_sites
        context[active] = uniform(bp[active], g) < 0.5
        strength = -np.log(uniform(bp, g))
    external = np.full(n, -1, dtype=np.int8)
    if model.exogenous_read_share:
        g = rng("exogenous", contig)
        keys, index = _windows(bp, model.exogenous_window_bp)
        mapped = (uniform(keys, g) < model.exogenous_window_fraction)[index]
        external[mapped] = uniform(bp[mapped], g) < model.exogenous_alt_probability
    return Shared(site, context, strength, external, model, contig, rng, regions)
