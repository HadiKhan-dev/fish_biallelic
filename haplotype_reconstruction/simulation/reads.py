"""Sequencing reads of simulated individuals (the generating read model, never the inference one).

Two samplers, chosen by ``ReadModel.read_length_bp``:

* independent sites (0): per cell, depth ~ Poisson(depth x sample factor / (1 - dropout share))
  and ALT reads ~ Binomial(depth, p_g), p = (error_rate, heterozygote_alt_probability,
  1 - error_rate); a lognormal sample factor (mean one, coefficient of variation depth_cv) and one
  contiguous dropout tract of dropout_fraction of the sites per sample are drawn only when
  configured. heterozygote_alt_probability exists only here: this sampler has no reads, so a
  per-cell balance is its whole law;
* paired-end fragments (> 0): per sample, fragment starts form a Poisson process along the contig;
  a fragment has insert length F ~ Normal(fragment_mean_bp, fragment_sd_bp) rounded and clipped to
  [50 bp, mean + 6 sd], comes from one of the sample's two haplotypes with probability 1/2 and is
  read over read_length_bp at each end (bases of overlapping mates counted once). The start rate is
  depth / E[bases covered per fragment], so every site keeps the Poisson(depth) marginal while
  neighbouring sites become dependent. depth_cv and dropout_fraction act as above. Allelic imbalance
  is read-level (reference mapping bias): each mate fails to align, losing every base it covers, with
  probability 1 - exp(-reference_bias k**reference_bias_power), k the ALT alleles of the fragment's
  homologue at the sites under that mate's own span, so reads of a haplotype that differs densely from
  the reference lose most. A lost first mate leaves the overlap to the second. A kept read therefore
  shows its homologue's alleles at every site it covers; the error rate acts on homozygous cells only.

Both short-read samplers independently leave each covered base uncalled with probability
uncalled_base_probability. Configured depth is before this loss. Binomial thinning of the
REF/ALT counts is equivalent to tossing a separate coin for each hit, including hits sharing
one fragment. The loss is drawn at the end of each sample's stream, after all other draws.

Optional site factors multiply shared mean-one lognormal draws by a uniform retained
share in a Bernoulli-impaired fraction of sites/windows. Loss is not renormalised:
depth means unimpaired depth, with expected sample mean
depth * (1 - site_loss_fraction / 2) * (1 - site_loss_fine_fraction / 2).
Independent fine-window loss multiplies the existing shared site factor, using the
same uniform-retained-share law and draws after the coarse lognormal and C1 loss.
Regional factors are independent mean-one lognormal draws per sample/physical window,
from the sample's own regional stream; the reads are then sampled once at those intensities.
With regional CV zero that stream is not created and no count changes. Optional independent gamma cell factors have mean one
and variance count_dispersion. Conditional depth is Poisson in both samplers, hence gamma
mixing gives negative-binomial marginals, Var(D | sample, site) = mu + alpha * mu**2.
Fragments are drawn at the maximum target factor per sample and site-hits thinned to their
target intensity, retaining the shared fragment's homologue. No extra draws or arithmetic
on the unmodified rates occur when these options are off.

* long reads (long_read_mean_bp > 0): per sample, read starts form a Poisson process along the contig; a read has
  length ~ Lognormal (mean long_read_mean_bp, log-SD long_read_length_sigma) rounded and clipped to
  [LONG_READ_MIN_BP, exp(log-mean + LONG_READ_SIGMA_LIMIT x SD)], comes from one homologue with probability 1/2 and
  covers every site it spans; depth_cv, dropout_fraction, site and regional factors and count_dispersion act as for
  fragments. Each read draws its own error rate e = 10**(-Q/10), Q ~ Normal(read_quality_mean, read_quality_sd)
  clipped to [READ_QUALITY_MIN, READ_QUALITY_MAX], used at every site it covers (errors correlated within a read).
  At a covered site a read's base is: lost to a deletion error (e (1 - substitution_share) / 2), to a substitution
  into a third base (2 e substitution_share / 3) or to reference bias (1 - exp(-reference_bias k**power), k = the
  read homologue's ALT alleles within reference_bias_window_bp, the site included);
  read as the other allele (substitution, e substitution_share / 3; an ALT base also as REF with probability
  reference_pull x e / mean e); or kept. At a context site (a contig-level share context_sites, all samples alike), the
  allele that extends a homopolymer (drawn per site) has an extra indel probability
  min(1, e (1 - substitution_share) context_factor s_i), s_i a mean-one exponential strength of the site (run length
  and sequence vary between sites), of which context_convert is read as the other allele and the rest lost. The causes
  combine as independent hazards. Cross-sample reads: below.
  Context sites come from the contig stream after every draw of the other samplers, so those are unchanged.

Cross-sample reads. Uniform foreign reads (foreign_read_share > 0, long reads and paired-end fragments): each read or
fragment comes, with that probability, from a uniform other sequenced sample's homologue (the read's own homologue
choice), whole (both mates), with the sampler's own geometry, depth thinning and mapping loss (k counted on the donor
homologue's alleles); errors then follow the donor's genotype. Per-library contamination (contamination_share law or
an explicit contamination_samples list; every sampler): a contaminated library takes each read from its one donor
with probability its share (a single donor per library, as heavy contamination or a mix-up usually is; the law draws
the donor uniformly among the other sequenced samples, genome-wide, from simulation.contamination_level keyed by the
generating seed and the sample identifier). Both draw from the read batch's stream after the homologue choice, uniform
foreign reads first (exactly the long-read sampler's earlier draws), and only when their share is positive; the
independent-site sampler replaces each read by a donor read with probability the share after its other draws.

Exogenous (other-species) reads, any sampler (exogenous_read_share > 0): a share exogenous_window_fraction of the
occupied windows of exogenous_window_bp (shared by all samples, drawn from the contig stream after every other draw)
is conserved enough for another species' reads to map; each site there carries that species' base, ALT with
probability exogenous_alt_probability, fixed per site (one foreign genome), REF otherwise. A sample's exogenous reads
are the share s of its mapped reads (s from simulation.exogenous_level, genome-wide per sample: contaminated with
probability exogenous_sample_fraction at exogenous_read_share x Exponential(1)), all placed inside the conserved
windows: depth there rises by depth x retention x factor x s / (1 - s) / exogenous_window_fraction. Reads follow the sampler's
geometry (paired mates, long reads, or independent sites), are clipped to their window (a read running into
non-conserved sequence fails there) and carry no sequencing error. They are drawn from the sample's own
simulation.exogenous_reads stream after the sampler and structure draws; nothing is drawn when the share is zero.

PCR duplicates (paired-end, duplicate_rate > 0): a library's rate d is duplicate_rate x Exponential(1) (clipped at
DUPLICATE_RATE_LIMIT; stream simulation.duplicate_level keyed by the generating seed and the sample identifier). Each
sequenced fragment has Poisson(d / (1 - d)) duplicates, so duplicates are a share d of the reads, and they are left in
the data (not marked; a pipeline that marks and removes them sees only a lower depth, which the depth law covers). A
duplicate repeats its parent's mapping, retention and alleles, including the parent's errors (a PCR or sequencing
error in the parent molecule repeats), and carries its own independent errors. Depth is the configured depth of
unique fragments plus the duplicates. Long reads and independent sites refuse the setting.

Library error factors (library_error_sigma > 0): libraries differ in DNA damage, PCR cycles and run quality, so each
draws one factor f = exp(sigma Z - sigma^2 / 2) (mean one; stream simulation.library_error keyed by the generating seed
and the sample identifier, the same on every contig and at any sample order). Its reads carry error_rate x f
(paired-end and independent-site samplers; the long-read quality law is not scaled), and the call-set layer converts
its REF reads at error-prone sites with the site's rate x f (simulation/artefacts.py). Only the increase is clipped:
a rate r becomes min(r f, max(r, LIBRARY_ERROR_RATE_LIMIT)), so a configured rate above the limit is never lowered.
Nothing is drawn when sigma is zero.

Chimeric long reads (chimera_share > 0): a read is chimeric with that probability, joined to a partner molecule of the
same library (length from the read-length law; cross-sample joins are the foreign-read mode's). The aligner maps each
segment to its own locus (primary and supplementary alignments) and soft-clips a segment too short to place: when the
read is the shorter segment and below chimera_min_segment_bp it is lost; with chimera_mismap_share it is instead
aligned contiguously at the partner's locus (a uniform position) and reports alleles unrelated to the local genotype
(the homologue's allele at a uniform other site). The draws come from the read batch's stream after the donor draws,
only when the share is positive.

Collapsed paralogs (simulation/structure.py, collapsed_fraction > 0): each copy of a collapsed segment that a sample
carries adds one homologue's depth (depth x factor / 2, times the sample's site and regional depth factors, which a
near-identical copy shares) of reads lying inside the segment, with the sampler's geometry, clipped to the segment,
carrying the copy's base at every site, under the same read-level mapping loss as own reads and with no sequencing
error. Neither the count dispersion (gamma cell factors) nor the dropout tract acts on them, so a dropout tract inside
a segment shows only copy reads (both default off). They come from the stream simulation.sv.collapsed (read seed,
"reads", sample index) after the exogenous reads.

Structure (simulation/structure.py): a homologue inside a deletion it carries gives no reads (the molecule samplers
drop its hits, and independent-site reads at such cells are assigned to homologues at 1/2 and redrawn per homologue),
and each carried duplication copy adds Poisson reads of its own allele at the per-homologue expected depth. These
draws use one stream per sample, simulation.sv.reads, after the sampler's own draws.

Random streams: the factors shared by all samples (sample depth factors, site factors)
and one seed come from the contig's stream; each sample's own draws (cell factors, depth or
fragments, dropout tract, alleles) come from its own stream, simulation.sample_reads(seed, sample
index). Blocks of samples are therefore simulated in parallel with the same result at any worker
count, because each sample stream is indexed independently of its execution block.

Batches (both read samplers): a sample's reads are drawn in batches of consecutive reads, at most READ_BATCH_READS
and, in expectation, READ_BATCH_INCIDENCES read-site incidences each, so the working memory is bounded at any depth.
The read count (or the per-window counts) comes first from the sample's stream; each read's start (within its window),
length, homologue, quality, foreign donor and thinning mark, and each incidence's draws, are independent across reads
and incidences, so batching changes no law. The first batch draws from the sample's stream in the order above, so a
sample whose reads fit in one batch draws exactly as unbatched; later batches draw from simulation.read_batch(seed,
sample index, batch); the dropout tract is drawn from the sample's stream after the first batch. The batch size is
fixed by the read model and the contig, so the counts are the same at any worker count.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri, pdtr, pdtrc, pdtrik

from ..core.errors import SettingsError
from ..core.kernels import kernel, ro_view
from ..core.positions import insertion_indices
from ..core.random import stream
from .artefacts import redraw_balance
from .design import ReadModel
from .haplotypes import keyed_stream
from .parameters import (
    CONTAMINATION_SHARE_LIMIT,
    DUPLICATE_RATE_LIMIT,
    EXOGENOUS_SHARE_LIMIT,
    FRAGMENT_QUANTILES,
    FRAGMENT_SD_LIMIT,
    LIBRARY_ERROR_RATE_LIMIT,
    LONG_READ_MIN_BP,
    LONG_READ_SIGMA_LIMIT,
    MINIMUM_FRAGMENT_BP,
    READ_BATCH_INCIDENCES,
    READ_BATCH_READS,
    READ_QUALITY_MAX,
    READ_QUALITY_MIN,
)
from .structure import StructureReads, structural_counts, sv_stream

# Fragment-length quantiles used to compute the expected bases covered per fragment.


@lru_cache(maxsize=1)
def _fragment_ndtri() -> np.ndarray:
    """Precomputed standard-normal quantiles for FRAGMENT_QUANTILES (constant across all samples/contigs)."""
    arr = ndtri((np.arange(FRAGMENT_QUANTILES) + 0.5) / FRAGMENT_QUANTILES)
    arr.flags.writeable = False
    return arr


@lru_cache(maxsize=64)
def _paired_covered_bases(r: int, mean: float, sd: float) -> tuple[int, int, float]:
    """Cached (f_min, f_max, expected covered bases) for the clipped normal paired-end fragment law."""
    f_min = MINIMUM_FRAGMENT_BP
    f_max = max(f_min, int(math.ceil(mean + FRAGMENT_SD_LIMIT * sd)) + 1)
    lengths = np.clip(np.rint(mean + sd * _fragment_ndtri()), f_min, f_max)
    return f_min, f_max, float(np.mean(np.minimum(lengths, 2 * r)))


@lru_cache(maxsize=64)
def _long_read_length_params(mean: float, sigma: float) -> tuple[float, float, int, int, float]:
    """Cached (mu, sigma, f_min, f_max, expected covered bases) for the clipped lognormal long-read law."""
    mu = math.log(mean) - sigma * sigma / 2
    f_min = LONG_READ_MIN_BP
    f_max = max(f_min + 1, int(math.ceil(math.exp(mu + LONG_READ_SIGMA_LIMIT * sigma))) + 1)
    lengths = np.clip(np.rint(np.exp(mu + sigma * _fragment_ndtri())), f_min, f_max)
    return mu, sigma, f_min, f_max, float(np.mean(lengths))


@lru_cache(maxsize=64)
def _mean_error_value(quality_mean: float, quality_sd: float) -> float:
    """Cached mean per-base error rate of a long read under the clipped Phred law."""
    quality = np.clip(quality_mean + quality_sd * _fragment_ndtri(), READ_QUALITY_MIN, READ_QUALITY_MAX)
    return float(np.mean(10.0 ** (-quality / 10)))


def _sorted_window_inverse(positions: np.ndarray, window_bp: int) -> tuple[int, np.ndarray]:
    """Return (n_windows, inverse int64[L]) matching np.unique(positions // window_bp, return_inverse=True) in O(L)."""
    bins = np.asarray(positions) // window_bp
    if len(bins) == 0:
        return 0, np.empty(0, dtype=np.int64)
    if len(bins) == 1 or bool(np.all(bins[1:] >= bins[:-1])):
        changes = np.empty(len(bins), dtype=np.bool_)
        changes[0] = False
        if len(bins) > 1:
            np.not_equal(bins[1:], bins[:-1], out=changes[1:])
        inverse = np.cumsum(changes, dtype=np.int64)
        return int(inverse[-1]) + 1, inverse
    windows, inverse = np.unique(bins, return_inverse=True)
    return len(windows), inverse


def _sorted_window_ids(positions: np.ndarray, window_bp: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (unique_window_ids int64[W], inverse int64[L]) for ``positions // window_bp`` in O(L) (D02-19)."""
    bins = np.asarray(positions, dtype=np.int64) // int(window_bp)
    if len(bins) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(bins) == 1 or bool(np.all(bins[1:] >= bins[:-1])):
        changes = np.empty(len(bins), dtype=np.bool_)
        changes[0] = False
        if len(bins) > 1:
            np.not_equal(bins[1:], bins[:-1], out=changes[1:])
        inverse = np.cumsum(changes, dtype=np.int64)
        first = np.empty(len(bins), dtype=np.bool_)
        first[0] = True
        if len(bins) > 1:
            first[1:] = changes[1:]
        return np.ascontiguousarray(bins[first], dtype=np.int64), inverse
    windows, inverse = np.unique(bins, return_inverse=True)
    return np.ascontiguousarray(windows, dtype=np.int64), np.ascontiguousarray(inverse, dtype=np.int64)


_SM64_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_SM64_M1 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_M2 = np.uint64(0x94D049BB133111EB)
_SM64_TAG_MUL = np.uint64(0xD6E8FEB86659FD93)
_INV_2_53 = 1.0 / float(1 << 53)


def _splitmix64_vec(base_seed: int, tag: int, keys: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 counter PRF mapping ``(base_seed, tag, key) -> uint64`` independently per key (D02-19)."""
    with np.errstate(over="ignore"):
        z = (
            np.uint64(int(base_seed) & 0xFFFFFFFFFFFFFFFF)
            + np.uint64(int(tag) & 0xFFFFFFFFFFFFFFFF) * _SM64_TAG_MUL
            + (np.asarray(keys, dtype=np.int64).view(np.uint64) + np.uint64(1)) * _SM64_GAMMA
        )
        z = (z ^ (z >> np.uint64(30))) * _SM64_M1
        z = (z ^ (z >> np.uint64(27))) * _SM64_M2
        return z ^ (z >> np.uint64(31))


def _window_uniform(base_seed: int, tag: int, keys: np.ndarray) -> np.ndarray:
    """Independent per-window Uniform(0, 1) draws keyed strictly by physical window index (D02-19)."""
    u53 = (_splitmix64_vec(base_seed, tag, keys) >> np.uint64(11)).astype(np.float64)
    # The midpoint at the top of a 53-bit grid can round to exactly
    # one, outside the finite range of inverse distribution functions.
    return np.minimum((u53 + 0.5) * _INV_2_53, np.nextafter(1.0, 0.0))


def _window_lognormal(base_seed: int, tag_a: int, tag_b: int, mu: float, sigma: float, keys: np.ndarray) -> np.ndarray:
    """Independent per-window Lognormal(mu, sigma) draws via Box-Muller keyed by physical window index (D02-19)."""
    u1 = _window_uniform(base_seed, tag_a, keys)
    u2 = _window_uniform(base_seed, tag_b, keys)
    z = np.sqrt(-2.0 * np.log(u1)) * np.cos((2.0 * math.pi) * u2)
    return np.exp(mu + sigma * z)


@dataclass(frozen=True)
class ReadInputs:
    """Everything one contig's per-sample read draws read: haplotypes int8[N, L], sorted positions
    int64[L], the sample depth factors float64[N] and site factors float64[L] (or None) drawn once for all samples,
    and the seed of the per-sample streams. Shared read-only with the workers simulating blocks of samples."""

    hap0: NDArray[np.int8]
    hap1: NDArray[np.int8]
    positions: NDArray[np.int64]
    factor: NDArray[np.float64]
    site_factor: NDArray[np.float64] | None
    depth: float
    model: ReadModel
    seed: int
    # Long-read mode: int8 [L], -1 = ordinary site, else the allele extending a homopolymer (context site).
    context: NDArray[np.int8] | None = None
    # Long-read mode: float64 [L], each context site's indel multiplier over context_factor (mean-one exponential).
    context_strength: NDArray[np.float64] | None = None
    # Structural variants of the analysed haplotypes (simulation/structure.py), or None.
    structure: StructureReads | None = None
    # Exogenous reads: the other species' base int8[L] (-1 outside conserved windows) and each sample's share
    # float64[N] of its mapped reads (None: every sample at exogenous_read_share); None when off.
    exogenous_allele: NDArray[np.int8] | None = None
    exogenous_share: NDArray[np.float64] | None = None
    # Collapsed paralogs (simulation/structure.py): segments int64[P] (half-open bp), each sample's copies int8[N, P]
    # and the copies' base int8[L] (-1 outside every segment); None when off.
    collapsed_start: NDArray[np.int64] | None = None
    collapsed_end: NDArray[np.int64] | None = None
    collapsed_copies: NDArray[np.int8] | None = None
    collapsed_allele: NDArray[np.int8] | None = None
    # Unsequenced contamination donors' collapsed copies int8[M, P], or None.
    collapsed_donor_copies: NDArray[np.int8] | None = None
    # Per-sample cross-sample contamination: each library's share float64[N] of reads from its donor and the donor's
    # row int64[N] (-1 clean); None when off.
    contamination_share: NDArray[np.float64] | None = None
    contamination_donor: NDArray[np.int64] | None = None
    # Unsequenced contamination donors' haplotypes int8[M, L] (donor rows N..N+M-1), or None.
    donor_hap0: NDArray[np.int8] | None = None
    donor_hap1: NDArray[np.int8] | None = None
    # Unsequenced contamination donors' structural presence bool[M, 2, L] and extra copies int8[M, 2, L], or None.
    donor_present: NDArray[np.bool_] | None = None
    donor_copies: NDArray[np.int8] | None = None
    # PCR duplicates (paired-end): each library's duplicate rate float64[N]; None when off.
    duplicate_rate: NDArray[np.float64] | None = None
    # Library error factors float64[N] (mean one); None when off.
    error_factor: NDArray[np.float64] | None = None
    # Gate G1i (simulation/injection.py): the haplotypes before replacement and the replaced cells; None when clean.
    original0: NDArray[np.int8] | None = None
    original1: NDArray[np.int8] | None = None
    injected: NDArray[np.bool_] | None = None
    # Contig-wide aggregates populated once by precompute_read_aggregates (None = compute on demand).
    foreign_copy_totals: tuple[NDArray[np.int64], NDArray[np.int64]] | tuple[()] | None = None
    has_any_deletion: bool | None = None
    collapsed_totals: NDArray[np.float64] | None = None
    bias_bounds: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None
    cohort_window_alt: tuple[NDArray[np.integer], NDArray[np.integer]] | None = None
    # Independent-site balance follows each actual diploid emitter, before mixing or adding copy reads.
    balance_dispersion: float = 0.0
    balance_samples: tuple[str, ...] = ()
    # Fragment windows, widths and marker offsets, then the finer read-end index and its width.
    window_grid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None = None


def precompute_read_aggregates(inputs: ReadInputs) -> ReadInputs:
    """Populate contig-wide read aggregates once so multi-block ``read_rows`` avoids repeating O(N * L) scans."""
    model = inputs.model
    n_sequenced, sites = inputs.hap0.shape
    has_foreign_reads = bool(
        model.foreign_read_share and (model.read_length_bp or model.long_read_mean_bp) and n_sequenced > 1
    )
    foreign_copy_totals: tuple[NDArray[np.int64], NDArray[np.int64]] | tuple[()] | None = None
    has_any_deletion: bool | None = None
    if inputs.structure is not None:
        has_any_deletion = bool(not inputs.structure.present.all())
        if has_foreign_reads:
            if (inputs.structure.copies >= 0).any():
                c0 = (inputs.structure.copies == 0).sum(axis=(0, 1), dtype=np.int64)
                c1 = (inputs.structure.copies == 1).sum(axis=(0, 1), dtype=np.int64)
                c0.setflags(write=False)
                c1.setflags(write=False)
                foreign_copy_totals = (c0, c1)
            else:
                foreign_copy_totals = ()
    collapsed_totals: NDArray[np.float64] | None = None
    if inputs.collapsed_copies is not None and has_foreign_reads:
        collapsed_totals = inputs.collapsed_copies.sum(axis=0, dtype=np.float64)
        collapsed_totals.setflags(write=False)
    bias_bounds: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None
    cohort_window_alt: tuple[NDArray[np.integer], NDArray[np.integer]] | None = None
    if model.long_read_mean_bp and model.reference_bias:
        bias_win = int(model.reference_bias_window_bp)
        lo_b = insertion_indices(inputs.positions, inputs.positions - bias_win)
        hi_b = insertion_indices(inputs.positions, inputs.positions + bias_win, right=True)
        lo_b.setflags(write=False)
        hi_b.setflags(write=False)
        bias_bounds = (lo_b, hi_b)
        if has_foreign_reads and sites > 0:
            widths = hi_b - lo_b
            mean_w = float(widths.mean())
            if mean_w > 64.0 and float(inputs.depth) * float(model.foreign_read_share) * mean_w > 2.0:
                max_w = int(widths.max())
                cwa_dtype: type[np.integer] = (
                    np.uint16 if max_w <= 65_535 else (np.int32 if max_w <= 2_147_483_647 else np.int64)
                )
                cohort_present = inputs.structure.present if (inputs.structure is not None and has_any_deletion) else None
                cwa0: NDArray[np.integer] = np.empty((n_sequenced, sites), dtype=cwa_dtype)
                cwa1: NDArray[np.integer] = np.empty((n_sequenced, sites), dtype=cwa_dtype)
                buf = np.empty(sites + 1, dtype=np.int64)
                buf[0] = 0
                for r_i in range(n_sequenced):
                    for h_i, dest in ((0, cwa0), (1, cwa1)):
                        src = inputs.hap0[r_i] if h_i == 0 else inputs.hap1[r_i]
                        if cohort_present is not None:
                            src = np.where(cohort_present[r_i, h_i], src, 0)
                        np.cumsum(src, dtype=np.int64, out=buf[1:])
                        dest[r_i] = buf[hi_b] - buf[lo_b]
                cwa0.setflags(write=False)
                cwa1.setflags(write=False)
                cohort_window_alt = (cwa0, cwa1)
    return replace(
        inputs,
        foreign_copy_totals=foreign_copy_totals,
        has_any_deletion=has_any_deletion,
        collapsed_totals=collapsed_totals,
        bias_bounds=bias_bounds,
        cohort_window_alt=cohort_window_alt,
        window_grid=_read_grid(inputs.positions, model),
    )


def read_inputs(
    hap0: NDArray[np.int8],
    hap1: NDArray[np.int8],
    positions: NDArray[np.int64],
    depth: float,
    model: ReadModel,
    rng: np.random.Generator,
) -> ReadInputs:
    """Draw the factors shared by all samples and the per-sample stream seed from the contig's stream ``rng``."""
    hap0 = np.ascontiguousarray(hap0, dtype=np.int8)
    hap1 = np.ascontiguousarray(hap1, dtype=np.int8)
    positions = np.ascontiguousarray(positions, dtype=np.int64)
    samples, sites = hap0.shape
    if (model.read_length_bp or model.long_read_mean_bp) and (
        positions.shape != (sites,) or np.any(np.diff(positions) < 0)
    ):
        raise SettingsError("fragment sampling needs sorted positions aligned with the haplotypes")
    factor = np.ascontiguousarray(_sample_factors(samples, model, rng), dtype=np.float64)
    site_factor = (
        _site_factors(positions, model, rng)
        if model.site_depth_cv or model.site_loss_fraction or model.site_loss_fine_fraction else None
    )
    if site_factor is not None:
        site_factor = np.ascontiguousarray(site_factor, dtype=np.float64)
    seed = int(rng.integers(0, 2**63))
    context = strength = None
    if model.long_read_mean_bp:
        # Drawn after every released draw of this stream, so the other samplers are unchanged.
        context_seed = int(rng.integers(0, 2**63))
        at = _window_uniform(context_seed, 8, positions) < model.context_sites
        allele = _window_uniform(context_seed, 9, positions) < 0.5
        context = np.where(at, allele, -1).astype(np.int8)
        strength = -np.log(_window_uniform(context_seed, 10, positions))
    exogenous = None
    if model.exogenous_read_share:
        # Drawn after every other draw of this stream, so a configuration without exogenous reads is unchanged.
        # D02-19: key conserved-window draws by physical window index so adding/emptying one window never shifts others.
        exo_seed = int(rng.integers(0, 2**63))
        win_ids, inverse = _sorted_window_ids(positions, model.exogenous_window_bp)
        conserved = _window_uniform(exo_seed, 11, win_ids) < model.exogenous_window_fraction
        base = (_window_uniform(exo_seed, 12, positions) < model.exogenous_alt_probability).astype(np.int8)
        exogenous = np.ascontiguousarray(np.where(conserved[inverse], base, -1).astype(np.int8))
    return ReadInputs(
        hap0, hap1, positions, factor, site_factor, float(depth), model, seed, context, strength,
        exogenous_allele=exogenous,
    )


def exogenous_shares(sample_ids, model, seed) -> NDArray[np.float64]:
    """Each sample's genome-wide exogenous share (module docstring): contaminated with probability
    exogenous_sample_fraction, at exogenous_read_share x Exponential(1) clipped to EXOGENOUS_SHARE_LIMIT, from the
    stream simulation.exogenous_level keyed by the generating seed and the sample identifier (the same on every
    contig and at any sample order)."""
    shares = np.zeros(len(sample_ids))
    for row, sample in enumerate(sample_ids):
        g = stream("simulation.exogenous_level", seed=seed, key=str(sample))
        contaminated = g.random() < model.exogenous_sample_fraction
        level = model.exogenous_read_share * g.exponential(1.0)
        shares[row] = min(level, EXOGENOUS_SHARE_LIMIT) if contaminated else 0.0
    return shares


def contamination_levels(sample_ids, model, seed, extra_donors=()) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Each library's contamination share and donor row (module docstring), the same on every contig and at any sample
    order. An explicit list (contamination_samples, contamination_shares, optional contamination_donors) sets them
    exactly; a listed donor may be an unsequenced individual of an explicit pedigree (extra_donors, rows N..N+M-1 of
    the donor haplotypes). Otherwise the law: a library is contaminated with probability
    contamination_sample_fraction at contamination_share x Exponential(1), clipped at CONTAMINATION_SHARE_LIMIT, from
    one donor drawn uniformly among the other sequenced samples (stream simulation.contamination_level, keyed by the
    generating seed and the sample identifier; donors indexed in sorted identifier order)."""
    names = [str(s) for s in sample_ids]
    row = {s: i for i, s in enumerate(names)}
    shares = np.zeros(len(names))
    donors = np.full(len(names), -1, dtype=np.int64)
    ordered = sorted(names)
    rank = {s: i for i, s in enumerate(ordered)}
    n_others = len(ordered) - 1
    if model.contamination_samples:
        donor_row = dict(row, **{str(d): len(names) + k for k, d in enumerate(extra_donors)})
        unknown = [s for s in model.contamination_samples if s not in row]
        unknown += [d for d in model.contamination_donors if d not in donor_row]
        if unknown:
            raise SettingsError(f"contamination names samples that are not sequenced: {', '.join(unknown[:5])}")
        if not model.contamination_donors and n_others < 1:
            raise SettingsError(
                "contamination_samples without contamination_donors requires at least two sequenced samples"
            )
        for k, sample in enumerate(model.contamination_samples):
            shares[row[sample]] = model.contamination_shares[k]
            if model.contamination_donors:
                donors[row[sample]] = donor_row[model.contamination_donors[k]]
            else:
                g = stream("simulation.contamination_level", seed=seed, key=sample)
                pick = int(g.random() * n_others)
                donors[row[sample]] = row[ordered[pick + (pick >= rank[sample])]]
        return shares, donors
    if not model.contamination_share or len(names) < 2:
        return shares, donors
    for sample in names:
        g = stream("simulation.contamination_level", seed=seed, key=sample)
        contaminated = g.random() < model.contamination_sample_fraction
        level = model.contamination_share * g.exponential(1.0)
        pick = int(g.random() * n_others)
        donor = ordered[pick + (pick >= rank[sample])]
        if contaminated and level > 0:
            shares[row[sample]] = min(level, CONTAMINATION_SHARE_LIMIT)
            donors[row[sample]] = row[donor]
    return shares, donors


def duplicate_rates(sample_ids, model, seed) -> NDArray[np.float64]:
    """Each library's PCR duplicate rate: duplicate_rate x Exponential(1), clipped at DUPLICATE_RATE_LIMIT, from the
    stream simulation.duplicate_level keyed by the generating seed and the sample identifier (the same on every contig
    and at any sample order)."""
    rates = np.zeros(len(sample_ids))
    for row, sample in enumerate(sample_ids):
        g = stream("simulation.duplicate_level", seed=seed, key=str(sample))
        rates[row] = min(model.duplicate_rate * g.exponential(1.0), DUPLICATE_RATE_LIMIT)
    return rates


def library_error_factors(sample_ids, model, seed) -> NDArray[np.float64]:
    """Each library's error factor exp(sigma Z - sigma^2 / 2) (lognormal, mean one, sigma = library_error_sigma), from
    the stream simulation.library_error keyed by the generating seed and the sample identifier (the same on every
    contig and at any sample order)."""
    sigma = float(model.library_error_sigma)
    factors = np.ones(len(sample_ids))
    for row, sample in enumerate(sample_ids):
        g = stream("simulation.library_error", seed=seed, key=str(sample))
        factors[row] = math.exp(sigma * float(g.standard_normal()) - sigma * sigma / 2)
    return factors


def sample_depth_factors(sample_ids, model, seed) -> NDArray[np.float64]:
    """Each library's genome-wide depth factor (lognormal with CV = depth_cv, normalised to mean one), keyed by
    (seed, sample_id) so a library keeps consistent sequencing depth across all contigs and any sample order."""
    n = len(sample_ids)
    if not model.depth_cv or n == 0:
        return np.ones(n, dtype=np.float64)
    sigma = math.sqrt(math.log1p(float(model.depth_cv) ** 2))
    factors = np.empty(n, dtype=np.float64)
    for row, sample in enumerate(sample_ids):
        g = keyed_stream("simulation.sample_depth", seed, str(sample))
        factors[row] = math.exp(sigma * float(g.standard_normal()) - sigma * sigma / 2.0)
    factors /= factors.mean()
    return factors


def _with_error_rate(model: ReadModel, error_rate: float) -> ReadModel:
    """Shallow-copy a validated ReadModel with an adjusted library error_rate (skips full __post_init__)."""
    updated = copy.copy(model)
    object.__setattr__(updated, "error_rate", float(error_rate))
    return updated


def _expand_intervals(first: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand positive interval lengths ``size`` starting at ``first`` into ``(positions_idx, source_idx)``."""
    total = int(size.sum())
    offsets = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(size, dtype=np.int64) - size, size)
    return np.repeat(first, size) + offsets, np.repeat(np.arange(len(size), dtype=np.int64), size)


def _clone_rng(g: np.random.Generator) -> np.random.Generator:
    """Clone a Generator (including its BitGenerator state) so sub-batched passes keep exact draw order."""
    return np.random.Generator(copy.deepcopy(g.bit_generator))


def _advance_uniform(g: np.random.Generator, count: int) -> None:
    """Advance ``g`` by ``count`` uniform float64 draws in bounded 512 KiB chunks."""
    for lo in range(0, count, 65_536):
        g.random(min(65_536, count - lo))


def _advance_integers(g: np.random.Generator, high: int, count: int) -> None:
    """Advance ``g`` by ``count`` ``integers(0, high)`` draws in bounded 512 KiB chunks."""
    for lo in range(0, count, 65_536):
        g.integers(0, high, size=min(65_536, count - lo))


def _iter_interval_chunks(keep_idx: np.ndarray, first_k: np.ndarray, size_k: np.ndarray, max_inc: int):
    """Yield ``(site, src_idx)`` pairs of length ``<= max_inc`` covering positive intervals ``[first_k, first_k + size_k)``."""
    cap = max(1, int(max_inc))
    cs = np.cumsum(size_k, dtype=np.int64)
    j_lo = 0
    n_k = len(keep_idx)
    while j_lo < n_k:
        sz_lo = int(size_k[j_lo])
        if sz_lo > cap:
            r_one = int(keep_idx[j_lo])
            a_one = int(first_k[j_lo])
            b_one = a_one + sz_lo
            for p_lo in range(a_one, b_one, cap):
                p_hi = min(b_one, p_lo + cap)
                yield np.arange(p_lo, p_hi, dtype=np.int64), np.full(p_hi - p_lo, r_one, dtype=np.int64)
            j_lo += 1
        else:
            base = int(cs[j_lo - 1]) if j_lo > 0 else 0
            j_hi = max(j_lo + 1, int(np.searchsorted(cs, base + cap, side="right")))
            hits, src = _expand_intervals(first_k[j_lo:j_hi], size_k[j_lo:j_hi])
            yield hits, keep_idx[j_lo:j_hi][src]
            j_lo = j_hi


@kernel(overloads="i64[1], i64[1]:?", cache=True, nogil=True)
def _scatter_add_one_kernel(dest, site):
    for i in range(len(site)):
        dest[site[i]] += 1


@kernel(overloads="i64[1], i64[1]:?, i64[1]:?", cache=True, nogil=True)
def _scatter_add_weights_kernel(dest, site, weights):
    for i in range(len(site)):
        dest[site[i]] += weights[i]


def _accumulate_counts(
    dest: NDArray[np.int64],
    site: NDArray[np.integer],
    weights: NDArray[np.integer] | None = None,
) -> None:
    """Accumulate unit or integer-weighted hits at ``site`` into ``dest`` in O(len(site)) time."""
    n = len(site)
    if n == 0:
        return
    lo_s = int(site.min())
    hi_s = int(site.max())
    if lo_s < 0 or hi_s >= len(dest):
        raise IndexError("site index out of bounds for count accumulator")
    span_s = hi_s - lo_s + 1
    dense = span_s <= 2 * n
    if weights is None:
        if dense:
            idx = site if lo_s == 0 else site - lo_s
            dest[lo_s : hi_s + 1] += np.bincount(idx, minlength=span_s).astype(np.int64, copy=False)
        else:
            _scatter_add_one_kernel(dest, np.ascontiguousarray(site, dtype=np.int64))
        return
    w = np.ascontiguousarray(weights, dtype=np.int64)
    if len(w) != n:
        raise ValueError("weights and site must have the same length")
    if dense:
        # np.bincount(weights=...) sums in float64; keep it only when the worst-case sum is exact in float64 (<= 2**53).
        max_abs = max(abs(int(w.min())), abs(int(w.max())))
        if max_abs == 0:
            return
        if n * max_abs <= (1 << 53):
            idx = site if lo_s == 0 else site - lo_s
            dest[lo_s : hi_s + 1] += np.bincount(idx, weights=w, minlength=span_s).astype(np.int64)
            return
    _scatter_add_weights_kernel(dest, np.ascontiguousarray(site, dtype=np.int64), w)


def _window_grid(positions, lo, span, width):
    edges = lo + np.arange(0, span, width, dtype=np.int64)
    widths = np.minimum(width, lo + span - edges)
    bounds = ro_view(insertion_indices(positions, np.r_[edges, np.int64(lo + span)]))
    # Long-read windows can contain thousands of markers. An auxiliary index with about
    # eight markers per bucket costs at most another byte per site, independent of depth.
    step = min(width, -(-span // max(1, len(positions) // 8)))
    offsets = bounds
    if step < width:
        cuts = lo + np.arange(0, span, step, dtype=np.int64)
        offsets = ro_view(insertion_indices(positions, np.r_[cuts, np.int64(lo + span)]))
    return ro_view(edges), ro_view(widths), bounds, offsets, step


def _read_grid(positions, model):
    if not len(positions) or not (model.long_read_mean_bp or model.read_length_bp):
        return None
    if model.long_read_mean_bp:
        width = _long_read_lengths(model)[3]
    else:
        width = _paired_covered_bases(model.read_length_bp, model.fragment_mean_bp, model.fragment_sd_bp)[1]
    lo = int(positions[0]) - width
    return _window_grid(positions, lo, int(positions[-1]) + 1 - lo, width)


@kernel(overloads="i64[1]:ro*3, i64, i64", cache=True, nogil=True)
def _bracketed_sites(positions, queries, bounds, origin, width):
    """Search unordered endpoints within bounded bp buckets, one bisection step across a tile at a time."""
    result = np.empty(len(queries), dtype=np.int64)
    size = np.empty(128, np.int64)
    for first in range(0, len(queries), len(size)):
        stop = min(len(queries), first + len(size))
        largest = 0
        for i in range(first, stop):
            w = (queries[i] - origin) // width
            if w < 0 or w >= len(bounds) - 1:
                result[i] = 0 if w < 0 else len(positions)
                size[i - first] = 0
                continue
            result[i] = bounds[w]
            count = bounds[w + 1] - bounds[w]
            size[i - first] = count
            largest = max(largest, count)
        while largest > 1:
            for i in range(first, stop):
                count = size[i - first]
                if count > 1:
                    half = count // 2
                    result[i] += half * int(positions[result[i] + half] < queries[i])
                    size[i - first] -= half
            largest -= largest // 2
        for i in range(first, stop):
            if size[i - first]:
                result[i] += int(positions[result[i]] < queries[i])
    return result


def _read_columns(positions, queries, grid):
    edges, _, _, bounds, step = grid
    return _bracketed_sites(
        ro_view(np.ascontiguousarray(positions, dtype=np.int64)),
        ro_view(np.ascontiguousarray(queries, dtype=np.int64)), bounds, int(edges[0]), int(step)
    )


def _window_candidates(positions, target, lo: int, span: int, f_max: int, rate: float, rng, *, grid=None):
    """Build candidate read count ``n`` and window dict (empty when ``target is None``)."""
    if target is None:
        return int(rng.poisson(rate * span)), {}
    edges, widths, local, win_first, win_stop = _fragment_envelopes(
        positions, target, lo, span, f_max, return_bounds=True, grid=grid
    )
    per_window = rng.poisson(rate * local * widths)
    return int(per_window.sum()), dict(
        edges=edges,
        widths=widths,
        local=local,
        per_window=per_window,
        window_ends=np.cumsum(per_window),
        win_first=win_first,
        win_stop=win_stop,
        cum_weight=np.cumsum(local * widths),
    )


def _dropout_width(sites: int, dropout_fraction: float) -> int:
    """Dropout tract length in sites without IEEE-754 decimal truncation (e.g. 100 * 0.29 -> 29)."""
    if sites <= 0 or dropout_fraction <= 0.0:
        return 0
    return min(sites - 1, max(0, int(math.floor(sites * dropout_fraction + 1e-12))))


def _dropout_stream(rng: np.random.Generator, dropout_key: tuple[int, int] | None) -> np.random.Generator:
    """Return an isolated dropout RNG stream that never advances ``rng``."""
    if dropout_key is not None:
        # Batch index 0 is never used by _batches (which uses rng for b == 0 and key=b>=1 for later batches).
        return stream("simulation.read_batch", seed=dropout_key[0], index=dropout_key[1], key=0)
    bg_state = rng.bit_generator.state
    inner = bg_state.get("state") if isinstance(bg_state, dict) else None
    if isinstance(inner, dict) and "state" in inner and "inc" in inner:
        s0 = int(inner["state"]) & ((1 << 64) - 1)
        s1 = int(inner["inc"]) & ((1 << 64) - 1)
        return np.random.default_rng(np.random.SeedSequence([s0, s1, 0xD007]))
    digest = hashlib.sha256(repr(bg_state).encode("utf-8")).digest()
    words = [int.from_bytes(digest[k : k + 4], "little") for k in range(0, 16, 4)]
    return np.random.default_rng(np.random.SeedSequence(words))


def _apply_dropout(
    counts: np.ndarray,
    alt: np.ndarray | None,
    width: int,
    rng,
    sample_state,
    disp,
    *,
    dropout_key: tuple[int, int] | None = None,
) -> None:
    """Zero one contiguous dropout tract of ``width`` sites from an isolated stream and record state."""
    cut = 0
    if width:
        sites = len(counts)
        drop_rng = _dropout_stream(rng, dropout_key)
        cut = int(drop_rng.integers(0, sites - width + 1))
        counts[cut : cut + width] = 0
        if alt is not None:
            alt[cut : cut + width] = 0
    if sample_state is not None:
        sample_state["dropout_slice"] = (cut, width)
        sample_state["dispersion"] = disp


OWN, LIBRARY_DONOR = -1, -2  # donor codes of a read: its own molecule, or the contaminated library's one donor


def _donor_alleles(donor, site, side, cohort, contamination, *, cohort_present=None, lib_present=None):
    """(alleles, heterozygous) int64/bool of donor hits: a row >= 0 is a sequenced sample (uniform foreign reads),
    LIBRARY_DONOR the library's donor, whose two haplotype rows travel in ``contamination`` (only those rows enter a
    read block, sequenced or not)."""
    alleles = np.empty(len(site), dtype=np.int64)
    het = np.empty(len(site), dtype=bool)
    library = donor == LIBRARY_DONOR
    if library.any():
        d0, d1 = contamination[2], contamination[3]
        s, o = site[library], side[library]
        alleles[library] = np.where(o == 0, d0[s], d1[s])
        h_lib = d0[s] != d1[s]
        if lib_present is not None:
            h_lib &= lib_present[0, s] & lib_present[1, s]
        het[library] = h_lib
    uniform = ~library
    if uniform.any():
        d, s, o = donor[uniform], site[uniform], side[uniform]
        alleles[uniform] = np.where(o == 0, cohort[0][d, s], cohort[1][d, s])
        h_uni = cohort[0][d, s] != cohort[1][d, s]
        if cohort_present is not None:
            h_uni &= cohort_present[d, 0, s] & cohort_present[d, 1, s]
        het[uniform] = h_uni
    return alleles, het


def _filter_present_hits(site, owner, donor_at_hit, present, cohort_present, lib_present):
    """Boolean mask of hits originating from physically present (non-deleted) DNA of the molecule's actual owner."""
    n = len(site)
    if n == 0 or (present is None and cohort_present is None and lib_present is None):
        return None
    if donor_at_hit is None:
        return None if present is None else present[owner, site]
    here = np.ones(n, dtype=bool)
    own_mask = donor_at_hit == OWN
    if present is not None and own_mask.any():
        here[own_mask] = present[owner[own_mask], site[own_mask]]
    if lib_present is not None:
        lib_mask = donor_at_hit == LIBRARY_DONOR
        if lib_mask.any():
            here[lib_mask] = lib_present[owner[lib_mask], site[lib_mask]]
    if cohort_present is not None:
        uni_mask = donor_at_hit >= 0
        if uni_mask.any():
            here[uni_mask] = cohort_present[donor_at_hit[uni_mask], owner[uni_mask], site[uni_mask]]
    return here


@kernel(overloads="i64[1]:ro", cache=True, nogil=True)
def _weight_splits(keys):
    """Index a nondecreasing cumulative weight vector once for all chimera batches.

    The nonnegative float64 keys are in integer order. Split on the highest differing bit,
    so at most 64 levels are visited even with extreme depth skew or repeated plateaus.
    For a range [a, b), the first of its b-a-1 slots stores the split, followed by its
    left and right subtrees. Equal endpoints denote an entire constant range.
    """
    tree = np.empty(len(keys), dtype=np.int64)
    pending = np.empty((65, 3), dtype=np.int64)
    pending[0, 0], pending[0, 1], pending[0, 2] = 0, len(keys), 0
    count = 1
    while count:
        count -= 1
        a, b, node = pending[count, 0], pending[count, 1], pending[count, 2]
        if b - a <= 1:
            continue
        differing = keys[a] ^ keys[b - 1]
        if not differing:
            tree[node] = -1
            continue
        bit = 1
        while differing > 1:
            differing >>= 1
            bit <<= 1
        mid = a + 1
        while not (keys[mid] & bit):
            mid += 1
        tree[node] = mid
        pending[count, 0], pending[count, 1], pending[count, 2] = a, mid, node + 1
        count += 1
        pending[count, 0], pending[count, 1], pending[count, 2] = mid, b, node + mid - a
        count += 1
    return tree


@kernel(overloads="f64[1]:ro, i64[1]:ro*2, f64[1]:ro", cache=True, nogil=True)
def _weighted_windows(weight, tree, offsets, draws):
    """First cumulative weight strictly above each draw, skipping zero-weight windows."""
    selected = np.empty(len(draws), dtype=np.int64)
    for i in range(len(draws)):
        x = draws[i]
        # A direct bracket usually suffices. A dense or rounding-adjacent bracket
        # takes the bounded radix path to respect the exact cumulative float values.
        bucket = min(int(x / weight[-1] * len(weight)), len(weight) - 1)
        start, stop = offsets[bucket], offsets[bucket + 1]
        if (stop - start <= 8 and (not start or weight[start - 1] <= x)
                and (stop == len(weight) or weight[stop] > x)):
            while start < stop and weight[start] <= x:
                start += 1
            selected[i] = start
            continue
        lo, hi, node = 0, len(weight), 0
        while hi - lo > 1:
            mid = tree[node]
            if mid < 0:
                break
            if weight[mid] > x:
                hi = mid
                node += 1
            else:
                node += mid - lo
                lo = mid
        selected[i] = lo if weight[lo] > x else hi
    return selected


def _place_reads(g, k, lo, span, windows):
    """(starts, envelopes or None) of k new reads drawn as the sampler draws its own: uniform over the span, or with
    target windows a window chosen in proportion to its envelope x width, uniform within it, with its envelope."""
    if not windows:
        return lo + g.integers(0, span, size=k), None
    weight = windows.get("cum_weight")
    if weight is None:
        weight = np.cumsum(windows["local"] * windows["widths"])
        windows["cum_weight"] = weight
    draws = g.random(k) * weight[-1]
    if len(weight) <= 1024:
        w = np.searchsorted(weight, draws, side="right")
    else:
        if "weight_splits" not in windows:
            windows["weight_splits"] = ro_view(_weight_splits(ro_view(weight.view(np.int64))))
            cuts = np.linspace(0.0, weight[-1], len(weight) + 1)
            windows["weight_offsets"] = ro_view(insertion_indices(weight, cuts, right=True))
        w = _weighted_windows(
            ro_view(weight), windows["weight_splits"], windows["weight_offsets"], ro_view(draws)
        )
    np.minimum(w, len(weight) - 1, out=w)
    return windows["edges"][w] + np.floor(g.random(k) * windows["widths"][w]).astype(np.int64), windows["local"][w]


def _chimera_split(g, start, length, which, error, donor, envelope, model, lo, span, windows):
    """Chimeric long reads (module docstring): each chimeric read of length L is split at a uniform junction. One
    piece stays at the read's locus; the partner piece is placed at a uniform locus (drawn as the sampler draws reads)
    with its own homologue, so coverage is conserved. The shorter piece is lost below chimera_min_segment_bp, or with
    chimera_mismap_share aligned contiguously after the longer piece, where it reports unrelated alleles. Returns the
    extended read arrays and the mismapped mark."""
    m = len(start)
    mismapped = np.zeros(m, dtype=bool)
    chimeric = np.flatnonzero(g.random(m) < model.chimera_share)
    k = len(chimeric)
    if not k:
        return start, length, which, error, donor, envelope, mismapped
    total = length[chimeric]
    own = np.minimum(np.maximum(1, np.rint(g.random(k) * total)).astype(np.int64), total)
    part = total - own
    p_start, p_envelope = _place_reads(g, k, lo, span, windows)
    p_which = g.integers(0, 2, size=k)
    min_seg = model.chimera_min_segment_bp
    own_short = own < min_seg
    part_short = part < min_seg
    shorter_own = own <= part
    # A short segment (< min_seg) is soft-clipped unless the aligner maps the whole chimeric molecule contiguously
    # at the longer segment's locus (chimera_mismap_share, when total >= min_seg). When split/clipped (not mismapped),
    # every segment below min_seg is dropped (including both when both halves fall below min_seg).
    any_short = own_short | part_short
    mis = (
        any_short & (total >= min_seg) & (g.random(k) < model.chimera_mismap_share)
        if model.chimera_mismap_share
        else np.zeros(k, bool)
    )
    a_mis = mis & shorter_own
    b_mis = mis & ~shorter_own
    a_start = start[chimeric].copy()
    a_len = np.where(own_short & ~mis, 0, own)
    b_start = p_start.copy()
    b_len = np.where(part_short & ~mis, 0, part)
    # A mismapped shorter piece is aligned right after the longer piece, at that piece's locus and envelope.
    a_start = np.where(a_mis, b_start + part, a_start)
    b_start = np.where(b_mis, start[chimeric] + own, b_start)
    start, length = start.copy(), length.copy()
    start[chimeric], length[chimeric], mismapped[chimeric] = a_start, a_len, a_mis
    start = np.concatenate((start, b_start))
    length = np.concatenate((length, b_len))
    which = np.concatenate((which, p_which))
    error = np.concatenate((error, error[chimeric]))
    mismapped = np.concatenate((mismapped, b_mis))
    if donor is not None:
        donor = np.concatenate((donor, donor[chimeric]))
    if envelope is not None:
        a_env = np.where(a_mis, p_envelope, envelope[chimeric])
        b_env = np.where(b_mis, envelope[chimeric], p_envelope)
        envelope = envelope.copy()
        envelope[chimeric] = a_env
        envelope = np.concatenate((envelope, b_env))
    return start, length, which, error, donor, envelope, mismapped


def _read_donors(g, m, which, model, cohort, contamination):
    """int64 [m]: each read's (or fragment's) donor row, -1 for the sample's own molecules; None when no read can be
    foreign. Uniform foreign reads (foreign_read_share, a uniform other sample per read) are drawn first, exactly as
    the long-read sampler always drew them; a contaminated library's reads then come from its one donor with
    probability its share (drawn only when the share is positive). The donor's homologue is the read's ``which``."""
    donor = None
    if model.foreign_read_share and cohort is not None and len(cohort[0]) > 1:
        foreign = g.random(m) < model.foreign_read_share
        other = g.integers(0, len(cohort[0]) - 1, size=m)
        donor = np.where(foreign, other + (other >= cohort[2]), OWN)
    if contamination is not None and contamination[0] > 0:
        mixed = g.random(m) < contamination[0]
        donor = np.where(mixed, LIBRARY_DONOR, OWN if donor is None else donor)
    return donor


def misread_alleles(hap0, hap1, rate, seed, index, keep=None):
    """The alleles that generate sample ``index``'s reads: each of its two alleles at every site flipped independently
    with probability ``rate`` (ReadModel.allele_misread), from the sample's own stream simulation.sample_misread (so
    the read streams are unchanged and a zero rate draws nothing). Only the sample's own reads see the flips: donors,
    the truth and the artefact layer keep the original alleles. ``keep`` bool[L] (or None): sites left unflipped, the
    cells whose genotype the injected redraw replaced (simulation/injection.py): in the observation model a redrawn
    genotype's reads follow it directly, (1 - eps) (K_d L)(g) + eps B."""
    g = stream("simulation.sample_misread", seed=seed, index=index)
    flips = g.random((2, len(hap0))) < rate
    if keep is not None:
        flips &= ~np.asarray(keep, dtype=bool)[None, :]
    return (np.where(flips[0], 1 - hap0, hap0).astype(np.int8), np.where(flips[1], 1 - hap1, hap1).astype(np.int8))


def read_rows(inputs: ReadInputs, first: int, stop: int, out: NDArray[np.integer] | None = None) -> NDArray[np.integer]:
    """REF/ALT counts int64[stop - first, L, 2] of samples first..stop-1, each from its own stream
    (simulation.sample_reads, the inputs' seed and the sample's index): any partition of the samples into blocks,
    simulated anywhere, gives the same counts. ``out`` (optional, integer [stop - first, L, 2]): written
    in place and returned instead (the simulation stage's shared int32 counts)."""
    model = inputs.model
    sample = _fragment_sample if model.read_length_bp else _site_sample
    if model.long_read_mean_bp:
        sample = _long_read_sample
    sites = inputs.hap0.shape[1]
    if out is None:
        out = np.zeros((stop - first, sites, 2), dtype=np.int64)
    elif out.shape != (stop - first, sites, 2):
        raise ValueError("read counts destination has the wrong shape")
    if sites == 0:
        return out
    n_sequenced = len(inputs.hap0)
    grid = inputs.window_grid if inputs.window_grid is not None else _read_grid(inputs.positions, model)
    # Hoist position-only window decompositions and bias bounds once across all samples in this block.
    region_windows = (
        _sorted_window_ids(inputs.positions, inputs.model.region_depth_window_bp)
        if inputs.model.region_depth_cv
        else None
    )
    exo_windows = None
    if inputs.exogenous_allele is not None:
        exo_inside = inputs.exogenous_allele >= 0
        if exo_inside.any():
            occupied = inputs.positions[exo_inside] // int(inputs.model.exogenous_window_bp)
            exo_windows = occupied[np.r_[True, occupied[1:] != occupied[:-1]]]
        else:
            exo_windows = np.empty(0, dtype=np.int64)
    bias_bounds = inputs.bias_bounds
    if bias_bounds is None and inputs.model.long_read_mean_bp and inputs.model.reference_bias:
        bias_win = int(inputs.model.reference_bias_window_bp)
        bias_bounds = (
            insertion_indices(inputs.positions, inputs.positions - bias_win),
            insertion_indices(inputs.positions, inputs.positions + bias_win, right=True),
        )
    foreign_copy_totals: tuple[NDArray[np.int64], NDArray[np.int64]] | None
    if inputs.foreign_copy_totals is not None:
        foreign_copy_totals = inputs.foreign_copy_totals if len(inputs.foreign_copy_totals) == 2 else None
    elif (
        inputs.structure is not None
        and inputs.model.foreign_read_share
        and (inputs.model.read_length_bp or inputs.model.long_read_mean_bp)
        and n_sequenced > 1
        and (inputs.structure.copies >= 0).any()
    ):
        foreign_copy_totals = (
            (inputs.structure.copies == 0).sum(axis=(0, 1), dtype=np.int64),
            (inputs.structure.copies == 1).sum(axis=(0, 1), dtype=np.int64),
        )
    else:
        foreign_copy_totals = None
    if inputs.structure is None:
        cohort_present = None
    elif inputs.has_any_deletion is not None:
        cohort_present = inputs.structure.present if inputs.has_any_deletion else None
    else:
        cohort_present = inputs.structure.present if not inputs.structure.present.all() else None
    collapsed_totals = inputs.collapsed_totals
    if collapsed_totals is None and (
        inputs.collapsed_copies is not None
        and inputs.model.foreign_read_share
        and (inputs.model.read_length_bp or inputs.model.long_read_mean_bp)
        and n_sequenced > 1
    ):
        collapsed_totals = inputs.collapsed_copies.sum(axis=0, dtype=np.float64)
    donor_alt_cache: tuple[OrderedDict[tuple[int, int], NDArray[np.integer]], dict[tuple[int, int], int]] | None = (
        (OrderedDict(), {})
        if (
            inputs.cohort_window_alt is None
            and bias_bounds is not None
            and inputs.model.foreign_read_share
            and n_sequenced > 1
        )
        else None
    )
    peak_window_sites: int | None = None
    if sites > 0 and (inputs.model.long_read_mean_bp or inputs.model.read_length_bp):
        if inputs.model.long_read_mean_bp:
            covered_block = _long_read_lengths(inputs.model)[4]
        else:
            covered_block = _paired_covered_bases(
                int(inputs.model.read_length_bp),
                float(inputs.model.fragment_mean_bp),
                float(inputs.model.fragment_sd_bp),
            )[2]
        peak_window_sites = int(
            _max_sites_in_window(
                np.ascontiguousarray(inputs.positions, dtype=np.int64), max(1, int(math.ceil(covered_block)))
            )
        )
    for row, i in enumerate(range(first, stop)):
        rng = stream("simulation.sample_reads", seed=inputs.seed, index=i)
        model = inputs.model
        if inputs.error_factor is not None:
            # The library's error susceptibility scales its base error rate (the long-read quality law is not scaled).
            # Only the increase is clipped: a configured rate above the limit is never lowered.
            model = _with_error_rate(
                model,
                min(model.error_rate * float(inputs.error_factor[i]), max(model.error_rate, LIBRARY_ERROR_RATE_LIMIT)),
            )
        own0, own1 = inputs.hap0[i], inputs.hap1[i]
        if inputs.model.allele_misread:
            redrawn = None if inputs.injected is None else inputs.injected[i]
            own0, own1 = misread_alleles(own0, own1, inputs.model.allele_misread, inputs.seed, i, keep=redrawn)
        args = (own0, own1, inputs.positions, inputs.depth, model, float(inputs.factor[i]))
        target = inputs.site_factor
        if inputs.model.region_depth_cv:
            # The regional factors have their own stream per sample, so the reads are sampled once and a
            # zero regional CV leaves the sample's read stream, and so every count, as it was.
            regional = _region_factors(
                inputs.positions, inputs.model, stream("simulation.sample_region", seed=inputs.seed, index=i),
                precomputed=region_windows,
            )
            target = regional if target is None else target * regional
        structure = inputs.structure
        cohort = (inputs.hap0, inputs.hap1, i)
        contamination = None
        share = 0.0
        lib_present = None
        if inputs.contamination_share is not None and inputs.contamination_share[i] > 0:
            # Only the donor's two haplotype rows enter the block (a sequenced sample or an unsequenced individual).
            share, d = float(inputs.contamination_share[i]), int(inputs.contamination_donor[i])
            rows = (inputs.hap0[d], inputs.hap1[d]) if d < n_sequenced else (
                inputs.donor_hap0[d - n_sequenced], inputs.donor_hap1[d - n_sequenced])
            contamination = (share, d, rows[0], rows[1])
            if structure is not None:
                if d < n_sequenced:
                    if cohort_present is not None and not structure.present[d].all():
                        lib_present = structure.present[d]
                elif inputs.donor_present is not None and not inputs.donor_present[d - n_sequenced].all():
                    lib_present = inputs.donor_present[d - n_sequenced]
        duplicate = 0.0 if inputs.duplicate_rate is None else float(inputs.duplicate_rate[i])
        present = None if structure is None else structure.present[i]
        own_has_del = bool(cohort_present is not None and present is not None and not present.all())
        foreign_has_del = bool(
            cohort_present is not None
            and model.foreign_read_share
            and (model.read_length_bp or model.long_read_mean_bp)
            and n_sequenced > 1
        )
        sample_state = {} if structure is not None else None
        donor_counts = None
        foreign_share = (
            float(model.foreign_read_share)
            if (model.foreign_read_share and (model.read_length_bp or model.long_read_mean_bp) and n_sequenced > 1)
            else 0.0
        )
        if model.long_read_mean_bp:
            context = None if inputs.context is None else (inputs.context, inputs.context_strength)
            counts = sample(
                *args, target, rng, context, present, cohort, contamination=contamination,
                batch_key=(inputs.seed, i), bias_bounds=bias_bounds, sample_state=sample_state,
                cohort_present=cohort_present if foreign_has_del else None, lib_present=lib_present,
                cohort_window_alt=inputs.cohort_window_alt, donor_alt_cache=donor_alt_cache,
                peak_window_sites=peak_window_sites, grid=grid,
            )
        elif model.read_length_bp:
            counts = sample(
                *args, target, rng, cohort=cohort, contamination=contamination, duplicate=duplicate,
                present=present if own_has_del else None, batch_key=(inputs.seed, i),
                sample_state=sample_state, cohort_present=cohort_present if foreign_has_del else None,
                lib_present=lib_present, peak_window_sites=peak_window_sites, grid=grid,
            )
        else:
            counts = sample(*args, target, rng, sample_state=sample_state, batch_key=(inputs.seed, i))
            if contamination is not None:
                # Independent sites: split own vs donor reads before structural thinning/duplications so recipient
                # deletions retain donor reads and recipient duplications are not double-attenuated by (1 - share)^2.
                counts, donor_counts = _split_site_contamination(
                    counts, contamination, model, rng, donor_present=lib_present
                )
            if inputs.balance_dispersion:
                # Balance is per library and source. A mix-up or deletion can leave zero own reads.
                # Use independent streams so donor counts never depend on recipient heterozygosity.
                sample_id = inputs.balance_samples[i]
                own_het = own0 != own1
                if own_has_del:
                    own_het &= present[0] & present[1]
                redraw_balance(
                    counts, counts.sum(axis=1), own_het, inputs.balance_dispersion,
                    model.heterozygote_alt_probability, keyed_stream("simulation.site_balance", inputs.seed, sample_id, "own"),
                )
                if donor_counts is not None:
                    donor_het = contamination[2] != contamination[3]
                    if lib_present is not None:
                        donor_het &= lib_present[0] & lib_present[1]
                    redraw_balance(
                        donor_counts, donor_counts.sum(axis=1), donor_het, inputs.balance_dispersion,
                        model.heterozygote_alt_probability,
                        keyed_stream("simulation.site_balance", inputs.seed, sample_id, "donor"),
                    )
        if structure is not None:
            has_own_sv = own_has_del or bool((structure.copies[i] >= 0).any())
            donor_copies = None
            if contamination is not None:
                d_row = contamination[1]
                cand_donor_copies = (
                    structure.copies[d_row]
                    if d_row < n_sequenced
                    else (None if inputs.donor_copies is None else inputs.donor_copies[d_row - n_sequenced])
                )
                if cand_donor_copies is not None and (cand_donor_copies >= 0).any():
                    donor_copies = cand_donor_copies
            foreign_copies = None
            if foreign_copy_totals is not None and share < 1.0:
                f_c0 = foreign_copy_totals[0] - (structure.copies[i] == 0).sum(axis=0, dtype=np.int64)
                f_c1 = foreign_copy_totals[1] - (structure.copies[i] == 1).sum(axis=0, dtype=np.int64)
                if f_c0.any() or f_c1.any():
                    foreign_copies = (f_c0, f_c1)
            if has_own_sv or donor_copies is not None or foreign_copies is not None:
                # Expected reads of one homologue copy in this library: base depth x sample, site, regional,
                # overdispersion and dropout factors. Own copies receive (1 - share) * (1 - foreign_share),
                # foreign copies share (1 - share) * foreign_share / (N - 1) each, and a contamination
                # donor's copies receive share.
                base_lam = np.full(sites, inputs.depth * float(inputs.factor[i]) / 2, dtype=np.float64)
                if target is not None:
                    base_lam = base_lam * target
                disp = sample_state.get("dispersion")
                if disp is not None:
                    base_lam = base_lam * disp
                dropout_slice = sample_state.get("dropout_slice")
                if dropout_slice is not None and dropout_slice[1] > 0:
                    cut, width = dropout_slice
                    base_lam /= 1.0 - width / sites
                    base_lam[cut : cut + width] = 0.0
                own_lam = base_lam * ((1.0 - share) * (1.0 - foreign_share))
                foreign_lam = (
                    base_lam * ((1.0 - share) * foreign_share / (n_sequenced - 1))
                    if foreign_copies is not None
                    else None
                )
                donor_lam = base_lam * share if donor_copies is not None else None
                error = _mean_other_allele_rate(model) if model.long_read_mean_bp else model.error_rate
                counts = structural_counts(
                    counts,
                    np.stack((own0, own1)),
                    structure.present[i],
                    structure.copies[i],
                    own_lam,
                    error,
                    sv_stream("simulation.sv.reads", inputs.seed, i),
                    thin=not model.long_read_mean_bp and not model.read_length_bp,
                    duplicate=duplicate,
                    foreign_copies=foreign_copies,
                    foreign_lam=foreign_lam,
                    donor_copies=donor_copies,
                    donor_lam=donor_lam,
                )
        if donor_counts is not None:
            counts = counts + donor_counts
        if inputs.exogenous_allele is not None:
            exo = model.exogenous_read_share if inputs.exogenous_share is None else float(inputs.exogenous_share[i])
            if exo > 0:
                counts = counts + _exogenous_counts(
                    inputs.positions, inputs.exogenous_allele, inputs.depth * float(inputs.factor[i]), exo, model,
                    stream("simulation.exogenous_reads", seed=inputs.seed, index=i), duplicate=duplicate,
                    precomputed_windows=exo_windows, grid=grid,
                )
        if inputs.collapsed_copies is not None and inputs.collapsed_copies[i].any():
            own_col_scale = (1.0 - share) * (1.0 - foreign_share)
            if own_col_scale > 0:
                counts = counts + _collapsed_counts(
                    inputs.positions, inputs.collapsed_allele, inputs.collapsed_start, inputs.collapsed_end,
                    inputs.collapsed_copies[i], inputs.depth * float(inputs.factor[i]) / 2 * own_col_scale, model,
                    sv_stream("simulation.sv.collapsed", inputs.seed, "reads", i), target, duplicate=duplicate,
                    bias_bounds=bias_bounds, grid=grid,
                )
        if collapsed_totals is not None and share < 1.0:
            foreign_col = (collapsed_totals - inputs.collapsed_copies[i]) / (n_sequenced - 1)
            if foreign_col.any():
                counts = counts + _collapsed_counts(
                    inputs.positions, inputs.collapsed_allele, inputs.collapsed_start, inputs.collapsed_end,
                    foreign_col, inputs.depth * float(inputs.factor[i]) / 2 * (1.0 - share) * foreign_share, model,
                    sv_stream("simulation.sv.collapsed", inputs.seed, "foreign-reads", i), target, duplicate=duplicate,
                    bias_bounds=bias_bounds, grid=grid,
                )
        if contamination is not None and inputs.collapsed_copies is not None:
            # The donor's own collapsed copies, at the share of the library that is the donor's.
            d = contamination[1]
            donor_copies = inputs.collapsed_copies[d] if d < n_sequenced else (
                None if inputs.collapsed_donor_copies is None else inputs.collapsed_donor_copies[d - n_sequenced])
            if donor_copies is not None and donor_copies.any():
                counts = counts + _collapsed_counts(
                    inputs.positions, inputs.collapsed_allele, inputs.collapsed_start, inputs.collapsed_end,
                    donor_copies, inputs.depth * float(inputs.factor[i]) / 2 * share, model,
                    sv_stream("simulation.sv.collapsed", inputs.seed, "donor-reads", i), target, duplicate=duplicate,
                    bias_bounds=bias_bounds, grid=grid,
                )
        if model.uncalled_base_probability:
            counts -= rng.binomial(counts, model.uncalled_base_probability)
        out[row] = counts
    return out


# Hard per-batch ceilings for _exogenous_counts / _collapsed_counts (~80 MiB read arrays + ~72 MiB expanded incidences).
_COLLAPSED_MAX_READS = 1 << 19
_COLLAPSED_MAX_INCIDENCES = 1 << 20
# Per-block LRU byte ceiling for _donor_window_alt full-contig prefix sums (AUDIT-11:164).
DONOR_ALT_CACHE_BYTES = 256 << 20


def _poisson_quantiles(rate, uniforms):
    """One Poisson rate, many independent uniforms. Bound the lookup
    table and invert the same CDF directly for large means or rare tails.
    """
    if rate == 0.0:
        return np.zeros_like(uniforms, dtype=np.int64)
    stop = min(4096, int(rate + 10.0 * math.sqrt(rate) + 16.0))
    table = pdtr(np.arange(stop), rate)
    counts = np.searchsorted(table, uniforms)
    # At the extreme high tail a CDF can round to one for many
    # successive counts. Invert the survival function there instead.
    tail = (counts == stop) | (uniforms > 1.0 - 1e-10)
    if tail.any():
        u = uniforms[tail]
        estimate = pdtrik(u, rate)
        k = np.ceil(np.where(np.isfinite(estimate), estimate, rate)).astype(np.int64)
        k = np.maximum(0, k)
        # Certify the quantile as the first integer reaching the target.
        # Bracket any misses directly, including underflow in the inverse.
        def reaches(x, q):
            safe = np.maximum(x, 0)
            return (x >= 0) & np.where(q > 0.5, pdtrc(safe, rate) <= 1.0 - q, pdtr(safe, rate) >= q)

        missing = ~reaches(k, u) | reaches(k - 1, u)
        if missing.any():
            q = u[missing]
            lo = np.full(len(q), -1, dtype=np.int64)
            hi = np.full(len(q), int(rate + 16 * math.sqrt(rate) + 64), dtype=np.int64)
            while np.any(hi - lo > 1):
                middle = lo + (hi - lo) // 2
                up = reaches(middle, q)
                lo = np.where(up, lo, middle)
                hi = np.where(up, middle, hi)
            k[missing] = hi
        counts[tail] = k
    return counts


def _exogenous_counts(positions, allele, depth, share, model, rng, duplicate=0.0, *, precomputed_windows=None, grid=None):
    """REF/ALT counts int64[L, 2] of one sample's exogenous reads (module docstring), from its own stream. duplicate:
    the library's PCR duplicate rate; each exogenous read then has Poisson(d / (1 - d)) duplicates (paired-end)."""
    sites = len(positions)
    out = np.zeros((sites, 2), dtype=np.int64)
    inside = allele >= 0
    if not inside.any():
        return out
    width = int(model.exogenous_window_bp)
    windows = precomputed_windows
    if windows is None:
        occupied = positions[inside] // width
        windows = occupied[np.r_[True, occupied[1:] != occupied[:-1]]]
    if not len(windows):
        return out
    # Occupied windows are marked conserved independently with probability exogenous_window_fraction, so expected
    # exogenous depth per conserved site is endogenous_depth * (share / (1 - share)) / exogenous_window_fraction
    # (independent of SNP spacing; includes expected site-loss retention so realised share matches ``share``).
    retention = (1.0 - model.site_loss_fraction / 2.0) * (1.0 - model.site_loss_fine_fraction / 2.0)
    exo_depth = depth * retention * share / (1.0 - share) / float(model.exogenous_window_fraction)
    exo_seed = int(rng.integers(0, 2**63))
    if not model.read_length_bp and not model.long_read_mean_bp:
        n = _poisson_quantiles(exo_depth, _window_uniform(exo_seed, 18, positions)) * inside
        out[:, 1] = np.where(allele == 1, n, 0)
        out[:, 0] = n - out[:, 1]
        return out
    if model.long_read_mean_bp:
        mu, sigma, f_min, f_max, covered = _long_read_lengths(model)
    else:
        r, mean, sd = int(model.read_length_bp), float(model.fragment_mean_bp), float(model.fragment_sd_bp)
        _, f_max, covered = _paired_covered_bases(r, mean, sd)
    # Poisson splitting gives independent window counts. Index the
    # geometry by (physical window, within-window read number), so
    # adding a window or changing a batch size cannot redraw its peers.
    rate = exo_depth * (width + f_max) / covered
    counts = _poisson_quantiles(rate, _window_uniform(exo_seed, 19, windows))
    offsets = np.empty(len(windows) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    bases = _splitmix64_vec(exo_seed, 20, windows)
    batch = max(1, min(int(READ_BATCH_READS), _COLLAPSED_MAX_READS))
    changes = np.zeros(sites + 1, dtype=np.int64)
    if grid is None:
        grid = _read_grid(positions, model)
    for first in range(0, int(offsets[-1]), batch):
        stop = min(first + batch, int(offsets[-1]))
        lo = int(np.searchsorted(offsets, first, side="right")) - 1
        hi = int(np.searchsorted(offsets, stop, side="left"))
        sizes = np.diff(np.clip(offsets[lo:hi + 1], first, stop))
        idx = np.repeat(np.arange(lo, hi), sizes)
        keys = bases[idx] + (np.arange(first, stop) - offsets[idx]).astype(np.uint64)
        left = windows[idx] * width
        right = left + width
        start = left - f_max + (_window_uniform(exo_seed, 21, keys) * (width + f_max)).astype(np.int64)
        z = ndtri(_window_uniform(exo_seed, 22, keys))
        if model.long_read_mean_bp:
            length = np.clip(np.rint(np.exp(mu + sigma * z)), f_min, f_max).astype(np.int64)
            ends = [(start, start + length)]
        else:
            length = np.clip(np.rint(mean + sd * z), MINIMUM_FRAGMENT_BP, f_max).astype(np.int64)
            first_end = start + np.minimum(length, r)
            ends = [(start, first_end), (np.maximum(start + length - r, first_end), start + length)]
        weight = 1
        if duplicate:
            weight = 1 + _poisson_quantiles(duplicate / (1.0 - duplicate), _window_uniform(exo_seed, 23, keys))
        # Every hit contributes the same copy count across its interval.
        # Endpoint differences replace a possibly huge read × marker list.
        for a, b in ends:
            lower = _read_columns(positions, np.clip(a, left, right), grid)
            upper = _read_columns(positions, np.clip(b, left, right), grid)
            np.add.at(changes, lower, weight)
            np.subtract.at(changes, upper, weight)
    depth_counts = np.cumsum(changes[:-1])
    depth_counts[~inside] = 0
    out[:, 1] = np.where(allele == 1, depth_counts, 0)
    out[:, 0] = depth_counts - out[:, 1]
    return out


def _collapsed_counts(
    positions, allele, start, end, copies, homologue_depth, model, rng, target=None, duplicate=0.0, *, bias_bounds=None,
    grid=None,
):
    """REF/ALT counts int64[L, 2] of one sample's reads from collapsed-paralog copies (structure.py), from its own
    stream. Each carried copy of a segment adds one homologue's depth of reads lying inside the segment, with the
    sampler's read geometry (independent sites, paired mates or long reads) and the copy's base at every site.

    target (float64[L] or None): the sample's site x regional depth factors, as for its own reads. A near-identical
    copy shares the segment's mappability, so its reads take the same factors: the independent-site rate is
    multiplied by them; read geometries are drawn at each segment's largest factor and each read's site hits kept
    with one uniform per read (hit kept when the uniform is below factor / segment maximum), the fragment sampler's
    construction. The read-level mapping loss applies as to own reads (module docstring), with k the copy's ALT
    alleles under the mate (paired) or within reference_bias_window_bp of the site (long reads). duplicate: the
    library's PCR duplicate rate (paired-end); each kept copy read has Poisson(d / (1 - d)) duplicates repeating its
    hits (copy reads carry no error), drawn after its other draws.

    Reads are processed in bounded batches (at most ``min(READ_BATCH_READS, _COLLAPSED_MAX_READS)`` reads and
    ``min(READ_BATCH_INCIDENCES, _COLLAPSED_MAX_INCIDENCES)`` expanded incidences per sub-batch, accumulating via
    ``_accumulate_counts``) so scratch memory stays bounded at any depth, read length or site clustering. Inputs that
    fit in a single batch execute the exact single-batch draw sequence; larger inputs preserve the identical joint
    distribution deterministically while interleaving RNG draws per batch (matching ``_exogenous_counts``).
    """
    sites = len(positions)
    out = np.zeros((sites, 2), dtype=np.int64)
    if sites == 0 or len(start) == 0:
        return out
    segment = insertion_indices(start, positions, right=True) - 1
    inside = (segment >= 0) & (positions < end[np.maximum(segment, 0)])
    if not model.read_length_bp and not model.long_read_mean_bp:
        rate = np.where(inside, copies[np.maximum(segment, 0)] * homologue_depth, 0.0)
        if target is not None:
            rate = rate * target
        n = rng.poisson(rate)
        out[:, 1] = np.where(allele == 1, n, 0)
        out[:, 0] = n - out[:, 1]
        return out
    if model.long_read_mean_bp:
        mu, sigma, f_min, f_max, covered = _long_read_lengths(model)
    else:
        r, mean, sd = int(model.read_length_bp), float(model.fragment_mean_bp), float(model.fragment_sd_bp)
        _, f_max, covered = _paired_covered_bases(r, mean, sd)
    # Each segment's largest depth factor (1 without factors): reads are drawn at it and thinned per read below.
    peak = np.ones(len(start))
    if target is not None:
        peak = np.zeros(len(start))
        np.maximum.at(peak, segment[inside], target[inside])
    # As for exogenous reads: starts uniform over [segment start - f_max, segment end) give every position of the
    # segment the same expected depth; a read keeps only its part inside the segment.
    widths = (end - start).astype(np.float64)
    n = rng.poisson(copies * homologue_depth * peak * (widths + f_max) / covered)
    total = int(n.sum())
    if total == 0:
        return out
    active = np.flatnonzero(n > 0)
    n_act = n[active]
    seg_n_sites = np.maximum(
        insertion_indices(positions, end[active]) - insertion_indices(positions, start[active]), 0
    ).astype(np.float64)
    exp_hits = float((seg_n_sites * np.minimum(covered / np.maximum(widths[active], 1.0), 1.0) * n_act).sum())
    if exp_hits == 0.0:
        return out
    seg_ends = np.cumsum(n_act, dtype=np.int64)
    max_reads = max(1, min(int(READ_BATCH_READS), _COLLAPSED_MAX_READS))
    max_inc = max(1, min(int(READ_BATCH_INCIDENCES), _COLLAPSED_MAX_INCIDENCES))
    per_read = max(exp_hits / total, 1.0)
    batch_reads = int(max(1, min(max_reads, max_inc // per_read)))
    copy_alt = allele == 1
    depth_counts = np.zeros(sites, dtype=np.int64)
    prefix = (
        np.r_[0, np.cumsum(copy_alt, dtype=np.int64)]
        if (not model.long_read_mean_bp and model.reference_bias)
        else None
    )
    win_alt = None
    dup_lam = duplicate / (1.0 - duplicate) if duplicate else 0.0
    long_bias = bool(model.long_read_mean_bp and model.reference_bias)
    if long_bias:
        bias_coeff = -float(model.reference_bias)
        bias_pow = float(model.reference_bias_power)

    def _get_win_alt():
        nonlocal win_alt
        if win_alt is None:
            win_alt = _window_alt_counts(
                copy_alt.astype(np.int8), positions, int(model.reference_bias_window_bp), bounds=bias_bounds
            )
        return win_alt

    def _emit_hits(hits: np.ndarray, r_idx: np.ndarray | int, which_b: np.ndarray, mark_b, dup_b) -> None:
        if not len(hits):
            return
        if mark_b is not None:
            assert target is not None
            keep_h = mark_b[r_idx] < target[hits] / peak[which_b[r_idx]]
            hits = hits[keep_h]
            if not isinstance(r_idx, int):
                r_idx = r_idx[keep_h]
            if not len(hits):
                return
        if long_bias:
            wa = _get_win_alt()
            hazard = -np.expm1(bias_coeff * wa[hits].astype(np.float64) ** bias_pow)
            kept_h = rng.random(len(hits)) >= hazard
            hits = hits[kept_h]
            if not isinstance(r_idx, int):
                r_idx = r_idx[kept_h]
            if not len(hits):
                return
        if dup_b is not None:
            if isinstance(r_idx, int):
                _accumulate_counts(depth_counts, hits, np.full(len(hits), int(1 + dup_b[r_idx]), dtype=np.int64))
            else:
                _accumulate_counts(depth_counts, hits, 1 + dup_b[r_idx])
        else:
            _accumulate_counts(depth_counts, hits)

    if grid is None:
        grid = _read_grid(positions, model)
    cursor = 0
    for b_lo in range(0, total, batch_reads):
        b_hi = min(total, b_lo + batch_reads)
        m = b_hi - b_lo
        s0, seg_cnt = _batch_window_counts(n_act, seg_ends, b_lo, m, cursor)
        cursor = s0 + len(seg_cnt) - 1
        which = np.repeat(active[s0 : cursor + 1], seg_cnt)
        lo, hi = start[which], end[which]
        first_start = lo - f_max + np.floor(rng.random(m) * (hi - lo + f_max)).astype(np.int64)
        if model.long_read_mean_bp:
            length = np.clip(np.rint(np.exp(rng.normal(mu, sigma, size=m))), f_min, f_max).astype(np.int64)
            a = _read_columns(positions, np.clip(first_start, lo, hi), grid)
            b = _read_columns(positions, np.clip(first_start + length, lo, hi), grid)
            spans = [(a, b)]
        else:
            length = np.clip(np.rint(rng.normal(mean, sd, size=m)), MINIMUM_FRAGMENT_BP, f_max).astype(np.int64)
            first_end = first_start + np.minimum(length, r)
            second_from = np.maximum(first_start + length - r, first_end)
            a1 = _read_columns(positions, np.clip(first_start, lo, hi), grid)
            b1 = _read_columns(positions, np.clip(first_end, lo, hi), grid)
            a2 = _read_columns(positions, np.clip(second_from, lo, hi), grid)
            b2 = _read_columns(positions, np.clip(first_start + length, lo, hi), grid)
            if prefix is not None:
                # The paired-end mapping loss of own reads (_mate_mapping_loss), on the copy's alleles.
                second_full = _read_columns(
                    positions, np.clip(np.maximum(first_start + length - r, first_start), lo, hi), grid
                )
                k = np.stack((prefix[b1] - prefix[a1], prefix[b2] - prefix[second_full]), axis=1).astype(np.float64)
                lost = rng.random(k.shape) < -np.expm1(-model.reference_bias * k**model.reference_bias_power)
                a2 = np.where(lost[:, 0], second_full, a2)
                b1 = np.where(lost[:, 0], a1, b1)
                b2 = np.where(lost[:, 1], a2, b2)
            spans = [(a1, b1), (a2, b2)]
        total_hits = sum(int(np.maximum(stop - first, 0).sum()) for first, stop in spans)
        if total_hits == 0:
            continue
        if total_hits <= max_inc:
            site_parts, read_parts = [], []
            for first, stop in spans:
                size = np.maximum(stop - first, 0)
                keep = size > 0
                if not np.any(keep):
                    continue
                hits, src = _expand_intervals(first[keep], size[keep])
                site_parts.append(hits)
                read_parts.append(np.flatnonzero(keep)[src])
            site = site_parts[0] if len(site_parts) == 1 else np.concatenate(site_parts)
            read = read_parts[0] if len(read_parts) == 1 else np.concatenate(read_parts)
            if target is not None:
                mark = rng.random(m)
                keep_h = mark[read] < target[site] / peak[which[read]]
                site, read = site[keep_h], read[keep_h]
            if long_bias:
                wa = _get_win_alt()
                hazard = -np.expm1(bias_coeff * wa[site].astype(np.float64) ** bias_pow)
                kept_h = rng.random(len(site)) >= hazard
                site, read = site[kept_h], read[kept_h]
            if duplicate:
                dup_copies = rng.poisson(dup_lam, size=m)
                _accumulate_counts(depth_counts, site, 1 + dup_copies[read])
            else:
                _accumulate_counts(depth_counts, site)
        else:
            mark = rng.random(m) if target is not None else None
            dup_copies = rng.poisson(dup_lam, size=m) if duplicate else None
            for first, stop in spans:
                keep_idx = np.flatnonzero(stop > first)
                if not len(keep_idx):
                    continue
                f_k = first[keep_idx]
                sz = stop[keep_idx] - f_k
                cs = np.cumsum(sz, dtype=np.int64)
                j_lo = 0
                n_k = len(keep_idx)
                while j_lo < n_k:
                    if int(sz[j_lo]) > max_inc:
                        r_one = int(keep_idx[j_lo])
                        a_one = int(f_k[j_lo])
                        b_one = a_one + int(sz[j_lo])
                        for p_lo in range(a_one, b_one, max_inc):
                            p_hi = min(b_one, p_lo + max_inc)
                            _emit_hits(np.arange(p_lo, p_hi, dtype=np.int64), r_one, which, mark, dup_copies)
                        j_lo += 1
                    else:
                        base = int(cs[j_lo - 1]) if j_lo > 0 else 0
                        j_hi = int(np.searchsorted(cs, base + max_inc, side="right"))
                        if j_hi <= j_lo:
                            j_hi = j_lo + 1
                        hits, src = _expand_intervals(f_k[j_lo:j_hi], sz[j_lo:j_hi])
                        _emit_hits(hits, keep_idx[j_lo:j_hi][src], which, mark, dup_copies)
                        j_lo = j_hi
    out[:, 1] = np.where(allele == 1, depth_counts, 0)
    out[:, 0] = depth_counts - out[:, 1]
    return out


def _mean_error(model) -> float:
    """Mean per-base error rate of a long read under the clipped Phred law."""
    return _mean_error_value(float(model.read_quality_mean), float(model.read_quality_sd))


def _mean_other_allele_rate(model) -> float:
    """Mean probability that a long read reports the other allele at an ordinary site (substitutions only)."""
    return _mean_error(model) * model.substitution_share / 3


def _sample_factors(samples, model, rng):
    factor = np.ones(samples)
    if model.depth_cv:
        sigma = np.sqrt(np.log1p(model.depth_cv**2))
        factor = rng.lognormal(-sigma * sigma / 2, sigma, size=samples)
        factor /= factor.mean()
    return factor


def _site_factors(positions, model, rng):
    """Shared lognormal times independent coarse/fine losses, without renormalisation.

    Population mean is (1 - coarse_fraction / 2) * (1 - fine_fraction / 2).

    Physical windows are anchored at bp zero; each window's draws are keyed strictly by its physical window
    index ``pos // window_bp`` (or site position when ``site_depth_window_bp == 0``) so adding, removing, or
    shifting one site across a window boundary never alters draws in any other window (D02-19).
    """
    sites = len(positions)
    if not model.site_depth_cv and not model.site_loss_fraction and not model.site_loss_fine_fraction:
        return np.ones(sites)
    base_seed = int(rng.integers(0, 2**63))
    if model.site_depth_window_bp:
        win_ids, inverse = _sorted_window_ids(positions, model.site_depth_window_bp)
    else:
        win_ids, inverse = np.asarray(positions, dtype=np.int64), None
    factor = np.ones(len(win_ids), dtype=np.float64)
    if model.site_depth_cv:
        sigma = math.sqrt(math.log1p(model.site_depth_cv**2))
        factor = _window_lognormal(base_seed, 1, 2, -sigma * sigma / 2.0, sigma, win_ids)
    if model.site_loss_fraction:
        impaired = _window_uniform(base_seed, 3, win_ids) < model.site_loss_fraction
        retained = 1.0 - _window_uniform(base_seed, 4, win_ids)
        factor *= np.where(impaired, retained, 1.0)
    factor = factor if inverse is None else factor[inverse]
    if model.site_loss_fine_fraction:
        fine_ids, fine_inverse = _sorted_window_ids(positions, model.site_loss_fine_window_bp)
        impaired = _window_uniform(base_seed, 5, fine_ids) < model.site_loss_fine_fraction
        retained = 1.0 - _window_uniform(base_seed, 6, fine_ids)
        factor *= np.where(impaired, retained, 1.0)[fine_inverse]
    return factor


def _region_factors(positions, model, rng, *, precomputed=None):
    """Independent mean-one sample-window lognormal factors; zero CV consumes no draw.

    Windows share the site-factor origin at bp zero and each window's lognormal draw is keyed strictly by its
    physical window index ``pos // region_depth_window_bp`` so creating or emptying one window never shifts
    factors in any other window on the contig (D02-19).
    """
    if not model.region_depth_cv:
        return np.ones(len(positions))
    base_seed = int(rng.integers(0, 2**63))
    if precomputed is None:
        win_ids, inverse = _sorted_window_ids(positions, model.region_depth_window_bp)
    elif isinstance(precomputed[0], np.ndarray):
        win_ids, inverse = precomputed
    else:
        win_ids, inverse = _sorted_window_ids(positions, model.region_depth_window_bp)
    sigma = math.sqrt(math.log1p(model.region_depth_cv**2))
    return _window_lognormal(base_seed, 7, 8, -sigma * sigma / 2.0, sigma, win_ids)[inverse]


def _fragment_envelopes(positions, target, lo, span, f_max, *, return_bounds: bool = False, grid=None):
    """Start windows of ``f_max`` bp over [lo, lo + span), with each window's thinning envelope.

    A fragment starting in window k covers sites only in [start, start + f_max), inside windows
    k and k + 1, so max(block maximum k, block maximum k + 1) bounds every target such a
    fragment can reach. Returns window starts, widths (the last may be shorter) and envelopes;
    a window that reaches no site has envelope zero and draws no fragment.
    """
    edges, widths, bounds, _, _ = _window_grid(positions, lo, span, f_max) if grid is None else grid
    first, stop = bounds[:-1], bounds[1:]
    block = np.zeros(len(edges))
    nonempty = stop > first
    if np.any(nonempty):
        # Blocks are disjoint and contiguous: each nonempty block runs to the next one's first site.
        block[nonempty] = np.maximum.reduceat(target, first[nonempty])
    local = block.copy()
    local[:-1] = np.maximum(block[:-1], block[1:])
    if return_bounds:
        return edges, widths, local, first, stop
    return edges, widths, local


def _site_sample(hap0, hap1, positions, depth, model, factor, site_factor, rng, *, sample_state=None, batch_key=None):
    """REF/ALT counts int64[L, 2] of one sample under the independent-site sampler, from its own stream (a
    contaminated library's own reads are split from its donor reads before the structure, and the donor reads are
    added after it: _split_site_contamination)."""
    sites = len(hap0)
    if sites == 0:
        return np.zeros((0, 2), dtype=np.int64)
    width = _dropout_width(sites, model.dropout_fraction)
    lam = np.full(sites, depth * factor / (1 - width / sites))
    if site_factor is not None:
        lam = lam * site_factor
    disp = None
    if model.count_dispersion:
        disp = rng.gamma(1 / model.count_dispersion, model.count_dispersion, size=sites)
        lam = lam * disp
    counts = rng.poisson(lam=lam)
    _apply_dropout(counts, None, width, rng, sample_state, disp, dropout_key=batch_key)
    dosage = hap0.astype(np.int64) + hap1
    alt = np.zeros_like(counts)
    for genotype, probability in enumerate(
        (model.error_rate, model.heterozygote_alt_probability, 1 - model.error_rate)
    ):
        mask = dosage == genotype
        if np.any(mask):
            alt[mask] = rng.binomial(counts[mask], probability)
    return np.stack((counts - alt, alt), axis=-1).astype(np.int64, copy=False)


def _split_site_contamination(counts, contamination, model, rng, *, donor_present=None):
    """Independent sites: split a library's reads into kept own reads and replacement donor reads."""
    share, _, d0, d1 = contamination
    counts = np.asarray(counts, dtype=np.int64)
    depth, alt = counts.sum(axis=1), counts[:, 1]
    replaced = rng.binomial(depth, share)
    own_depth = depth - replaced
    own_alt = rng.hypergeometric(alt, depth - alt, own_depth)
    if donor_present is None:
        dosage = d0.astype(np.int64) + d1
        p_alt = np.choose(dosage, (model.error_rate, model.heterozygote_alt_probability, 1 - model.error_rate))
        donor_alt = rng.binomial(replaced, p_alt)
        donor = np.stack((replaced - donor_alt, donor_alt), axis=-1)
    else:
        p0, p1 = donor_present[0], donor_present[1]
        both = p0 & p1
        hemi = p0 ^ p1
        donor_depth = np.where(both, replaced, 0)
        if hemi.any():
            donor_depth[hemi] = rng.binomial(replaced[hemi], 0.5)
        dosage = np.where(
            both,
            d0.astype(np.int64) + d1,
            np.where(p0, 2 * d0.astype(np.int64), 2 * d1.astype(np.int64)),
        )
        p_alt = np.choose(dosage, (model.error_rate, model.heterozygote_alt_probability, 1 - model.error_rate))
        donor_alt = rng.binomial(donor_depth, p_alt)
        donor = np.stack((donor_depth - donor_alt, donor_alt), axis=-1)
    own = np.stack((own_depth - own_alt, own_alt), axis=-1)
    return own, donor


@kernel(overloads="i64[1]:?, i64", cache=True, nogil=True)
def _max_sites_in_window(positions, window_bp):
    """Maximum site count in any half-open ``window_bp``-wide interval of sorted ``positions`` (O(L) time, O(1) RAM)."""
    n = len(positions)
    best = 0
    j = 0
    for i in range(n):
        pi = positions[i]
        while j < n and positions[j] - pi < window_bp:
            j += 1
        cnt = j - i
        if cnt > best:
            best = cnt
    return best


def _batch_size(bases_per_read, sites, span, *, positions=None, peak_window_sites=None):
    """Reads per batch of one sample (module docstring, Batches): at most READ_BATCH_READS, and READ_BATCH_INCIDENCES
    read-site incidences at the expected sites per read (covered bases per read x the contig's site density), guarded
    against sharply clustered sites whose peak ``bases_per_read`` window exceeds 4x the mean density (AUDIT-11:162).
    Fixed by the read model and the contig, never by depth or the sample's draws."""
    per_read = max(float(bases_per_read) * sites / max(span, 1), 1.0)
    if sites > 0:
        peak = peak_window_sites
        if peak is None and positions is not None:
            peak = int(
                _max_sites_in_window(
                    np.ascontiguousarray(positions, dtype=np.int64), max(1, int(math.ceil(float(bases_per_read))))
                )
            )
        if peak is not None and float(peak) > 4.0 * per_read + 32.0:
            per_read = float(peak)
    return int(max(1, min(READ_BATCH_READS, READ_BATCH_INCIDENCES // per_read)))


@kernel(overloads="i64[1]:ro, i64*3", cache=True, nogil=True)
def _batch_span(ends, cursor, start, stop):
    """Resume at the previous batch's last window, which may have residual reads."""
    while ends[cursor] <= start:
        cursor += 1
    first = cursor
    while ends[cursor] < stop:
        cursor += 1
    return first, cursor


def _batch_window_counts(per_window, window_ends, a, m, cursor=0):
    """Slice ``per_window`` to the exact fragment range ``[a, a + m)``, returning ``(w_lo, counts)``."""
    w_lo, w_hi = _batch_span(ro_view(window_ends), cursor, a, a + m)
    if w_lo == w_hi:
        return w_lo, np.array([m], dtype=np.int64)
    cnts = np.array(per_window[w_lo : w_hi + 1], dtype=np.int64, copy=True)
    prev_end = int(window_ends[w_lo - 1]) if w_lo > 0 else 0
    cnts[0] -= a - prev_end
    cnts[-1] -= int(window_ends[w_hi]) - (a + m)
    return w_lo, cnts


def _batches(
    rng, n, size, batch_key, edges=None, widths=None, local=None, window_ends=None,
    *, per_window=None, return_windows: bool = False, **_unused,
):
    """Yield (generator, reads, start, envelope[, w]) per batch of a sample's n reads: the sample's stream for the
    first batch, simulation.read_batch(seed, sample index, batch) after it. Starts are uniform over the contig span
    (lo is added by the caller via edges=None) or, with target windows, uniform within each read's window
    (window_ends: the cumulative per-window read counts), with that window's envelope."""
    cursor = 0
    if window_ends is not None and per_window is None:
        per_window = np.diff(window_ends, prepend=0)
    for b, a in enumerate(range(0, n, size)):
        g = rng if b == 0 else stream("simulation.read_batch", seed=batch_key[0], index=batch_key[1], key=b)
        m = min(n, a + size) - a
        if window_ends is None:
            yield (g, m, None, None, None) if return_windows else (g, m, None, None)
        else:
            w_lo, cnts = _batch_window_counts(per_window, window_ends, a, m, cursor)
            cursor = w_lo + len(cnts) - 1
            w = (
                np.full(m, w_lo, dtype=np.int64)
                if len(cnts) == 1
                else np.repeat(np.arange(w_lo, cursor + 1, dtype=np.int64), cnts)
            )
            start = edges[w] + g.integers(0, widths[w])
            env = local[w]
            yield (g, m, start, env, w) if return_windows else (g, m, start, env)


_EMPTY_I64 = np.empty(0, dtype=np.int64)
_EMPTY_I64.setflags(write=False)
_EMPTY_F64 = np.empty(0, dtype=np.float64)
_EMPTY_F64.setflags(write=False)
_EMPTY_B2 = np.empty((0, 0), dtype=np.bool_)
_EMPTY_B2.setflags(write=False)


@kernel(
    overloads=(
        "rng, i64[1], i64[1], i64[1]:ro*3, i8[1]:ro*4, f64[1]:ro, b[2]:ro, i64[1]:ro, i64[1]:ro, f64[1]:ro, "
        "i64[1]:ro, i64*7, f64*6"
    ),
    cache=True,
)
def _fragment_own_batch_kernel(
    g, counts, alt,
    positions, win_first, win_stop,
    h0, h1, h0_bias, h1_bias,
    target, present,
    edges, widths, local, win_counts,
    w_offset, m, lo, span, r, f_min, f_max,
    mean, sd, ref_bias, ref_pow, error_rate, dup_lam,
):
    """Fused paired-end own-molecule batch sampler using window-bracketed site lookup (~2-3 sites/window)."""
    n_win = len(win_stop)
    has_target = len(target) > 0
    has_present = present.shape[0] > 0
    fixed_len = np.int64(np.rint(mean))
    if fixed_len < f_min:
        fixed_len = f_min
    elif fixed_len > f_max:
        fixed_len = f_max
    outer_n = len(win_counts) if has_target else 1
    for j in range(outer_n):
        if has_target:
            cnt = win_counts[j]
            if cnt <= 0:
                continue
            w = w_offset + j
            s_lo = win_first[w]
            s_hi = win_stop[w + 1] if (w + 1) < n_win else win_stop[w]
            if s_lo >= s_hi:
                continue
            edge = edges[j]
            width = widths[j]
            env = local[j]
        else:
            cnt = m
            edge = lo
            width = span
            env = 1.0
            s_lo = 0
            s_hi = 0
        for _ in range(cnt):
            if has_target:
                st = edge + g.integers(0, width)
            else:
                st = lo + g.integers(0, span)
                w = (st - lo) // f_max
                s_lo = win_first[w]
                s_hi = win_stop[w + 1] if (w + 1) < n_win else win_stop[w]
                if s_lo >= s_hi:
                    continue
            if s_hi - s_lo > 16:
                lo_b = s_lo
                hi_b = s_hi
                while lo_b < hi_b:
                    mid = (lo_b + hi_b) >> 1
                    if positions[mid] < st:
                        lo_b = mid + 1
                    else:
                        hi_b = mid
                a1 = lo_b
            else:
                a1 = s_lo
                while a1 < s_hi and positions[a1] < st:
                    a1 += 1
            if a1 >= s_hi or positions[a1] >= st + f_max:
                continue
            if sd > 0.0:
                ln = np.int64(np.rint(g.normal(mean, sd)))
                if ln < f_min:
                    ln = f_min
                elif ln > f_max:
                    ln = f_max
            else:
                ln = fixed_len
            s2_end = st + ln
            if positions[a1] >= s2_end:
                continue
            f_end = st + (ln if ln < r else r)
            if s_hi - a1 > 16 and positions[a1 + 16] < f_end:
                lo_b = a1 + 17
                hi_b = s_hi
                while lo_b < hi_b:
                    mid = (lo_b + hi_b) >> 1
                    if positions[mid] < f_end:
                        lo_b = mid + 1
                    else:
                        hi_b = mid
                b1 = lo_b
            else:
                b1 = a1
                while b1 < s_hi and positions[b1] < f_end:
                    b1 += 1
            s2_full_bp = st + ln - r
            if s2_full_bp < st:
                s2_full_bp = st
            s2_st_bp = s2_full_bp if s2_full_bp > f_end else f_end
            if s2_st_bp <= f_end:
                a2 = b1
            elif s_hi - b1 > 16 and positions[b1 + 16] < s2_st_bp:
                lo_b = b1 + 17
                hi_b = s_hi
                while lo_b < hi_b:
                    mid = (lo_b + hi_b) >> 1
                    if positions[mid] < s2_st_bp:
                        lo_b = mid + 1
                    else:
                        hi_b = mid
                a2 = lo_b
            else:
                a2 = b1
                while a2 < s_hi and positions[a2] < s2_st_bp:
                    a2 += 1
            if s_hi - a2 > 16 and positions[a2 + 16] < s2_end:
                lo_b = a2 + 17
                hi_b = s_hi
                while lo_b < hi_b:
                    mid = (lo_b + hi_b) >> 1
                    if positions[mid] < s2_end:
                        lo_b = mid + 1
                    else:
                        hi_b = mid
                b2 = lo_b
            else:
                b2 = a2
                while b2 < s_hi and positions[b2] < s2_end:
                    b2 += 1
            if b1 <= a1 and b2 <= a2:
                continue
            ow = g.integers(0, 2)
            # The fragment's sites before reference bias. Every draw below is made for these, whatever alleles
            # they carry, so the stream does not depend on genotypes: a run with replaced genotypes keeps the
            # fragments, homologues, duplicates and error variates of the run without them.
            a1_all = a1
            b1_all = b1
            a2_all = a2
            b2_all = b2
            if ref_bias > 0.0:
                if s2_full_bp >= f_end:
                    s2_full = a2
                elif b1 - a1 > 16 and positions[a1 + 16] < s2_full_bp:
                    lo_b = a1 + 17
                    hi_b = b1
                    while lo_b < hi_b:
                        mid = (lo_b + hi_b) >> 1
                        if positions[mid] < s2_full_bp:
                            lo_b = mid + 1
                        else:
                            hi_b = mid
                    s2_full = lo_b
                else:
                    s2_full = a1
                    while s2_full < b1 and positions[s2_full] < s2_full_bp:
                        s2_full += 1
                hb = h0_bias if ow == 0 else h1_bias
                k1 = 0
                for p in range(a1, b1):
                    k1 += hb[p]
                k2 = 0
                for p in range(s2_full, b2):
                    k2 += hb[p]
                u1 = g.random()
                u2 = g.random()
                if k1 > 0 and u1 < -math.expm1(-ref_bias * (float(k1) ** ref_pow)):
                    a2 = s2_full
                    b1 = a1
                if k2 > 0 and u2 < -math.expm1(-ref_bias * (float(k2) ** ref_pow)):
                    b2 = a2
            mark = g.random() if has_target else 0.0
            dup_n = g.poisson(dup_lam) if dup_lam > 0.0 else 0
            for seg in range(2):
                p_lo = a1_all if seg == 0 else a2_all
                p_hi = b1_all if seg == 0 else b2_all
                for p in range(p_lo, p_hi):
                    if has_target and mark >= target[p] / env:
                        continue
                    if has_present and not present[ow, p]:
                        continue
                    flip = False
                    flips = 0
                    if error_rate > 0.0:
                        flip = g.random() < error_rate
                        if dup_n > 0:
                            flips = g.binomial(dup_n, error_rate)
                    if not ((a1 <= p and p < b1) or (a2 <= p and p < b2)):
                        continue  # a mate lost to reference bias: its draws are made, its sites are not read
                    a = int(h0[p]) if ow == 0 else int(h1[p])
                    is_het = (h0[p] != h1[p]) and ((not has_present) or (present[0, p] and present[1, p]))
                    if flip and not is_het:
                        a = 1 - a
                    counts[p] += 1
                    alt[p] += a
                    if dup_n > 0:
                        counts[p] += dup_n
                        if is_het or error_rate <= 0.0:
                            alt[p] += dup_n * a
                        else:
                            alt[p] += (dup_n - flips) if a == 1 else flips


@kernel(overloads="i64[1]:ro*6, i64", cache=True)
def _fragment_intervals_kernel(positions, win_first, win_stop, w_arr, start, length, r):
    """Window-bracketed mate interval scan returning only non-empty fragments ``(frag, a1, b1, a2, b2, s2_full)``."""
    m = len(start)
    n_win = len(win_stop)
    cap = m // 2 if m >= 32 else 16
    out_f = np.empty(cap, np.int64)
    out_a1 = np.empty(cap, np.int64)
    out_b1 = np.empty(cap, np.int64)
    out_a2 = np.empty(cap, np.int64)
    out_b2 = np.empty(cap, np.int64)
    out_s2f = np.empty(cap, np.int64)
    n_hit = 0
    for i in range(m):
        w = w_arr[i]
        s_lo = win_first[w]
        s_hi = win_stop[w + 1] if (w + 1) < n_win else win_stop[w]
        if s_lo >= s_hi:
            continue
        st = start[i]
        ln = length[i]
        s2_end = st + ln
        if s_hi - s_lo > 16:
            lo_b = s_lo
            hi_b = s_hi
            while lo_b < hi_b:
                mid = (lo_b + hi_b) >> 1
                if positions[mid] < st:
                    lo_b = mid + 1
                else:
                    hi_b = mid
            a1 = lo_b
        else:
            a1 = s_lo
            while a1 < s_hi and positions[a1] < st:
                a1 += 1
        if a1 >= s_hi or positions[a1] >= s2_end:
            continue
        f_end = st + (ln if ln < r else r)
        if s_hi - a1 > 16 and positions[a1 + 16] < f_end:
            lo_b = a1 + 17
            hi_b = s_hi
            while lo_b < hi_b:
                mid = (lo_b + hi_b) >> 1
                if positions[mid] < f_end:
                    lo_b = mid + 1
                else:
                    hi_b = mid
            b1 = lo_b
        else:
            b1 = a1
            while b1 < s_hi and positions[b1] < f_end:
                b1 += 1
        s2_full_bp = st + ln - r
        if s2_full_bp < st:
            s2_full_bp = st
        s2_st_bp = s2_full_bp if s2_full_bp > f_end else f_end
        if s2_st_bp <= f_end:
            a2 = b1
        elif s_hi - b1 > 16 and positions[b1 + 16] < s2_st_bp:
            lo_b = b1 + 17
            hi_b = s_hi
            while lo_b < hi_b:
                mid = (lo_b + hi_b) >> 1
                if positions[mid] < s2_st_bp:
                    lo_b = mid + 1
                else:
                    hi_b = mid
            a2 = lo_b
        else:
            a2 = b1
            while a2 < s_hi and positions[a2] < s2_st_bp:
                a2 += 1
        if s_hi - a2 > 16 and positions[a2 + 16] < s2_end:
            lo_b = a2 + 17
            hi_b = s_hi
            while lo_b < hi_b:
                mid = (lo_b + hi_b) >> 1
                if positions[mid] < s2_end:
                    lo_b = mid + 1
                else:
                    hi_b = mid
            b2 = lo_b
        else:
            b2 = a2
            while b2 < s_hi and positions[b2] < s2_end:
                b2 += 1
        if b1 <= a1 and b2 <= a2:
            continue
        if s2_full_bp >= f_end:
            s2_full = a2
        elif b1 - a1 > 16 and positions[a1 + 16] < s2_full_bp:
            lo_b = a1 + 17
            hi_b = b1
            while lo_b < hi_b:
                mid = (lo_b + hi_b) >> 1
                if positions[mid] < s2_full_bp:
                    lo_b = mid + 1
                else:
                    hi_b = mid
            s2_full = lo_b
        else:
            s2_full = a1
            while s2_full < b1 and positions[s2_full] < s2_full_bp:
                s2_full += 1
        if n_hit == cap:
            new_cap = cap * 2
            nf = np.empty(new_cap, np.int64)
            nf[:n_hit] = out_f[:n_hit]
            out_f = nf
            na1 = np.empty(new_cap, np.int64)
            na1[:n_hit] = out_a1[:n_hit]
            out_a1 = na1
            nb1 = np.empty(new_cap, np.int64)
            nb1[:n_hit] = out_b1[:n_hit]
            out_b1 = nb1
            na2 = np.empty(new_cap, np.int64)
            na2[:n_hit] = out_a2[:n_hit]
            out_a2 = na2
            nb2 = np.empty(new_cap, np.int64)
            nb2[:n_hit] = out_b2[:n_hit]
            out_b2 = nb2
            ns2 = np.empty(new_cap, np.int64)
            ns2[:n_hit] = out_s2f[:n_hit]
            out_s2f = ns2
            cap = new_cap
        out_f[n_hit] = i
        out_a1[n_hit] = a1
        out_b1[n_hit] = b1
        out_a2[n_hit] = a2
        out_b2[n_hit] = b2
        out_s2f[n_hit] = s2_full
        n_hit += 1
    return out_f[:n_hit], out_a1[:n_hit], out_b1[:n_hit], out_a2[:n_hit], out_b2[:n_hit], out_s2f[:n_hit]


def _fragment_sample(hap0, hap1, positions, depth, model, factor, site_factor, rng, *, batch_key, cohort=None,
                     contamination=None, duplicate=0.0, present=None, sample_state=None, cohort_present=None,
                     lib_present=None, peak_window_sites=None, grid=None):
    """REF/ALT counts int64[L, 2] of one sample under the paired-end fragment sampler, from its own stream (later
    read batches from their own: module docstring, Batches). cohort = (hap0 [N, L], hap1 [N, L], this sample's row)
    and contamination = (share, donor row) or None: a foreign fragment is drawn whole, both mates, from the donor's
    homologue, with the sampler's geometry, mapping loss and thinning (_read_donors). duplicate: the library's PCR
    duplicate rate d; each sequenced fragment then has Poisson(d / (1 - d)) duplicates (a share d of all reads), left
    in: a duplicate repeats its parent's mapping, retention and alleles with the parent's errors, and adds its own
    independent errors. Draws are indexed by fragment and site before mapping loss, including at heterozygous
    sites where the base errors are ignored. present: bool [2, L] or None;
    when given, the sample's own hits at a homologue's absent cells (a carried deletion) are removed here; donor hits
    are likewise filtered against cohort_present / lib_present when given."""
    sites = len(hap0)
    if sites == 0:
        return np.zeros((0, 2), dtype=np.int64)
    r = int(model.read_length_bp)
    mean, sd = float(model.fragment_mean_bp), float(model.fragment_sd_bp)
    f_min, f_max, covered_per_fragment = _paired_covered_bases(r, mean, sd)
    width = _dropout_width(sites, model.dropout_fraction)
    pos_c = np.ascontiguousarray(positions, dtype=np.int64)
    h0_c = np.ascontiguousarray(hap0, dtype=np.int8)
    h1_c = np.ascontiguousarray(hap1, dtype=np.int8)
    lo = int(pos_c[0]) - f_max
    span = int(pos_c[-1]) + 1 - lo
    counts = np.zeros(sites, dtype=np.int64)
    alt = np.zeros(sites, dtype=np.int64)
    rate = depth * factor / (1 - width / sites) / covered_per_fragment
    disp = None
    target = site_factor
    if model.count_dispersion:
        disp = rng.gamma(1 / model.count_dispersion, model.count_dispersion, size=sites)
        target = disp if site_factor is None else disp * site_factor
    if grid is None:
        grid = _window_grid(pos_c, lo, span, f_max)
    n, windows = _window_candidates(pos_c, target, lo, span, f_max, rate, rng, grid=grid)
    win_first, win_stop = grid[2][:-1], grid[2][1:]
    has_donor = bool(
        (model.foreign_read_share and cohort is not None and len(cohort[0]) > 1)
        or (contamination is not None and contamination[0] > 0)
    )
    size_b = _batch_size(covered_per_fragment, sites, span, positions=pos_c, peak_window_sites=peak_window_sites)
    if not has_donor:
        h0_bias = (
            np.ascontiguousarray(np.where(present[0], h0_c, np.int8(0)), dtype=np.int8)
            if (model.reference_bias and present is not None)
            else h0_c
        )
        h1_bias = (
            np.ascontiguousarray(np.where(present[1], h1_c, np.int8(0)), dtype=np.int8)
            if (model.reference_bias and present is not None)
            else h1_c
        )
        target_arr = _EMPTY_F64 if target is None else np.ascontiguousarray(target, dtype=np.float64)
        present_arr = _EMPTY_B2 if present is None else np.ascontiguousarray(present, dtype=np.bool_)
        dup_lam = duplicate / (1.0 - duplicate) if duplicate else 0.0
        cursor = 0
        for b, a in enumerate(range(0, n, size_b)):
            g = rng if b == 0 else stream("simulation.read_batch", seed=batch_key[0], index=batch_key[1], key=b)
            m = min(n, a + size_b) - a
            if target is not None:
                w_lo, cnts = _batch_window_counts(windows["per_window"], windows["window_ends"], a, m, cursor)
                w_hi = w_lo + len(cnts)
                cursor = w_hi - 1
                _fragment_own_batch_kernel(
                    g, counts, alt, pos_c, win_first, win_stop, h0_c, h1_c, h0_bias, h1_bias,
                    target_arr, present_arr,
                    windows["edges"][w_lo:w_hi], windows["widths"][w_lo:w_hi], windows["local"][w_lo:w_hi], cnts,
                    w_lo, m, lo, span, r, f_min, f_max,
                    mean, sd, float(model.reference_bias), float(model.reference_bias_power),
                    float(model.error_rate), float(dup_lam),
                )
            else:
                _fragment_own_batch_kernel(
                    g, counts, alt, pos_c, win_first, win_stop, h0_c, h1_c, h0_bias, h1_bias,
                    _EMPTY_F64, present_arr,
                    _EMPTY_I64, _EMPTY_I64, _EMPTY_F64, _EMPTY_I64,
                    0, m, lo, span, r, f_min, f_max,
                    mean, sd, float(model.reference_bias), float(model.reference_bias_power),
                    float(model.error_rate), float(dup_lam),
                )
    else:
        # Reference mapping bias (module docstring): cumulative ALT counts of each homologue give a mate's k in O(1).
        # Mask deleted alleles so absent ALT bases do not trigger phantom mapping loss on boundary-straddling mates.
        alt_prefix = None
        if model.reference_bias:
            h0_bias = np.where(present[0], h0_c, 0) if present is not None else h0_c
            h1_bias = np.where(present[1], h1_c, 0) if present is not None else h1_c
            alt_prefix = (np.r_[0, np.cumsum(h0_bias, dtype=np.int64)], np.r_[0, np.cumsum(h1_bias, dtype=np.int64)])
        for g, m, start, envelope, w_arr in _batches(rng, n, size_b, batch_key, return_windows=True, **windows):
            if start is None:
                start = lo + g.integers(0, span, size=m)
                w_arr = (start - lo) // f_max
            length = np.clip(np.rint(g.normal(mean, sd, size=m)), f_min, f_max).astype(np.int64)
            which = g.integers(0, 2, size=m)
            donor = _read_donors(g, m, which, model, cohort, contamination)
            frag_idx, a1, b1, a2, b2, s2_full = _fragment_intervals_kernel(
                pos_c, win_first, win_stop, w_arr, start, length, r
            )
            if not len(frag_idx):
                continue
            which_h = which[frag_idx]
            donor_h = None if donor is None else donor[frag_idx]
            env_h = None if envelope is None else envelope[frag_idx]
            intervals = ((a1, b1), (a2, b2))
            # Expand the original non-overlapping coverage. Replacements can change whether a mate
            # aligns, but must not move any subsequent random draw, even if neither mate aligns.
            mapped = None
            if alt_prefix is not None:
                mapped = _mate_mapping_loss(
                    intervals, pos_c, None, None, r, which_h, alt_prefix, model, g,
                    donor=donor_h, cohort=cohort, contamination=contamination,
                    second_full=s2_full, cohort_present=cohort_present, lib_present=lib_present,
                )
            max_inc = max(1, int(READ_BATCH_INCIDENCES))
            total_hits = sum(int(np.maximum(stop - first, 0).sum()) for first, stop in intervals)
            if total_hits == 0:
                continue

            def _emit_frag_hits(site, owner, fragment, mark_arr, dup_per_frag, *, draw_dup: bool, err_rng=None) -> None:
                if mark_arr is not None:
                    keep_t = mark_arr[fragment] < target[site] / env_h[fragment]
                    site, owner, fragment = site[keep_t], owner[keep_t], fragment[keep_t]
                    del keep_t
                donor_at_hit = None if donor_h is None else donor_h[fragment]
                here = _filter_present_hits(site, owner, donor_at_hit, present, cohort_present, lib_present)
                if here is not None:
                    site, owner, fragment = site[here], owner[here], fragment[here]
                    del here
                if not len(site):
                    return
                allele = np.where(owner == 0, h0_c[site], h1_c[site]).astype(np.int64)
                het = h0_c[site] != h1_c[site]
                if present is not None:
                    het &= present[0, site] & present[1, site]
                if donor_h is not None:
                    outside = donor_h[fragment] != OWN
                    if outside.any():
                        allele[outside], het[outside] = _donor_alleles(
                            donor_h[fragment][outside], site[outside], owner[outside], cohort, contamination,
                            cohort_present=cohort_present, lib_present=lib_present,
                        )
                g_e = g if err_rng is None else err_rng
                allele ^= (~het) & (g_e.random(len(site)) < model.error_rate)
                copies = alt_dup = None
                if duplicate:
                    if draw_dup:
                        copies = g.poisson(duplicate / (1.0 - duplicate), size=len(frag_idx))[fragment]
                    else:
                        assert dup_per_frag is not None
                        copies = dup_per_frag[fragment]
                    if copies.any():
                        repeated = copies > 0
                        flips = g.binomial(copies[repeated], model.error_rate)
                        flips[het[repeated]] = 0
                        alt_dup = copies * allele
                        alt_dup[repeated] += np.where(allele[repeated] == 1, -flips, flips)
                if mapped is not None:
                    # A surviving second mate can still read the overlap after loss of the first.
                    (left1, right1), (left2, right2) = mapped
                    aligned = ((site >= left1[fragment]) & (site < right1[fragment])) | (
                        (site >= left2[fragment]) & (site < right2[fragment])
                    )
                    site, allele = site[aligned], allele[aligned]
                    if alt_dup is not None:
                        copies, alt_dup = copies[aligned], alt_dup[aligned]
                _accumulate_counts(counts, site)
                _accumulate_counts(alt, site, allele)
                if alt_dup is not None:
                    _accumulate_counts(counts, site, copies)
                    _accumulate_counts(alt, site, alt_dup)

            if total_hits <= max_inc:
                site_parts, hap_parts, fragment_parts = [], [], []
                for first, stop in intervals:
                    size = stop - first
                    keep = size > 0
                    if not np.any(keep):
                        continue
                    hits, src = _expand_intervals(first[keep], size[keep])
                    active = np.flatnonzero(keep)
                    site_parts.append(hits)
                    hap_parts.append(which_h[active][src])
                    fragment_parts.append(active[src])
                site = np.concatenate(site_parts)
                owner = np.concatenate(hap_parts)
                fragment = np.concatenate(fragment_parts)
                del site_parts, hap_parts, fragment_parts
                mark = g.random(len(frag_idx)) if target is not None else None
                _emit_frag_hits(site, owner, fragment, mark, None, draw_dup=True)
                del site, owner, fragment
            else:
                mark = g.random(len(frag_idx)) if target is not None else None
                if duplicate:
                    # Preserve exact un-sub-batched RNG draw order: parent error uniforms, then dup_per_frag, then dup flips.
                    err_rng = _clone_rng(g)
                    total_kept = 0
                    for first, stop in intervals:
                        keep_idx = np.flatnonzero(stop > first)
                        if not len(keep_idx):
                            continue
                        f_k = first[keep_idx]
                        for site, frag_sub in _iter_interval_chunks(keep_idx, f_k, stop[keep_idx] - f_k, max_inc):
                            owner = which_h[frag_sub]
                            if mark is not None:
                                keep_t = mark[frag_sub] < target[site] / env_h[frag_sub]
                                site, owner, frag_sub = site[keep_t], owner[keep_t], frag_sub[keep_t]
                            donor_at_hit = None if donor_h is None else donor_h[frag_sub]
                            here = _filter_present_hits(site, owner, donor_at_hit, present, cohort_present, lib_present)
                            if here is not None:
                                site = site[here]
                            n_kept = len(site)
                            if n_kept:
                                total_kept += n_kept
                                _advance_uniform(g, n_kept)
                    if total_kept == 0:
                        continue
                    dup_per_frag = g.poisson(duplicate / (1.0 - duplicate), size=len(frag_idx))
                else:
                    err_rng = None
                    dup_per_frag = None
                for first, stop in intervals:
                    keep_idx = np.flatnonzero(stop > first)
                    if not len(keep_idx):
                        continue
                    f_k = first[keep_idx]
                    for site, frag_sub in _iter_interval_chunks(keep_idx, f_k, stop[keep_idx] - f_k, max_inc):
                        _emit_frag_hits(
                            site, which_h[frag_sub], frag_sub, mark, dup_per_frag, draw_dup=False, err_rng=err_rng
                        )
    _apply_dropout(counts, alt, width, rng, sample_state, disp, dropout_key=batch_key)
    return np.stack((counts - alt, alt), axis=-1).astype(np.int64, copy=False)


def _donor_alt_counts(lo, hi, rows, which, cohort, *, cohort_present=None):
    """int64 [n]: ALT alleles of donor homologue (rows, which) over the site intervals [lo, hi)."""
    size = np.maximum(hi - lo, 0)
    keep_idx = np.flatnonzero(size > 0)
    out = np.zeros(len(lo), dtype=np.int64)
    if not len(keep_idx):
        return out
    f_k = lo[keep_idx]
    sz = size[keep_idx]
    cap = max(1, int(READ_BATCH_INCIDENCES))
    if int(sz.sum()) <= cap:
        site, src = _expand_intervals(f_k, sz)
        row, side = rows[keep_idx][src], which[keep_idx][src]
        values = np.where(side == 0, cohort[0][row, site], cohort[1][row, site])
        if cohort_present is not None:
            values = np.where(cohort_present[row, side, site], values, 0)
        return np.bincount(keep_idx[src], weights=values, minlength=len(lo)).astype(np.int64)
    cs = np.cumsum(sz, dtype=np.int64)
    j_lo = 0
    n_k = len(keep_idx)
    while j_lo < n_k:
        sz_lo = int(sz[j_lo])
        if sz_lo > cap:
            r_one = int(keep_idx[j_lo])
            d_row = int(rows[r_one])
            d_side = int(which[r_one])
            a_one = int(f_k[j_lo])
            b_one = a_one + sz_lo
            hap_row = cohort[0][d_row] if d_side == 0 else cohort[1][d_row]
            acc = 0
            for p_lo in range(a_one, b_one, cap):
                p_hi = min(b_one, p_lo + cap)
                vals = hap_row[p_lo:p_hi]
                if cohort_present is not None:
                    vals = np.where(cohort_present[d_row, d_side, p_lo:p_hi], vals, 0)
                acc += int(vals.sum(dtype=np.int64))
            out[r_one] = acc
            j_lo += 1
        else:
            base = int(cs[j_lo - 1]) if j_lo > 0 else 0
            j_hi = max(j_lo + 1, int(np.searchsorted(cs, base + cap, side="right")))
            sub_idx = keep_idx[j_lo:j_hi]
            site, src = _expand_intervals(f_k[j_lo:j_hi], sz[j_lo:j_hi])
            row, side = rows[sub_idx][src], which[sub_idx][src]
            values = np.where(side == 0, cohort[0][row, site], cohort[1][row, site])
            if cohort_present is not None:
                values = np.where(cohort_present[row, side, site], values, 0)
            out[sub_idx] = np.bincount(src, weights=values, minlength=len(sub_idx)).astype(np.int64)
            j_lo = j_hi
    return out


def _mate_mapping_loss(intervals, positions, start, length, r, which, alt_prefix, model, g, donor=None, cohort=None,
                       contamination=None, *, second_full=None, cohort_present=None, lib_present=None):
    """Site intervals of the mates that align, under the read-level reference bias (module docstring).

    Each mate's k is the ALT count of the fragment's homologue over the sites of that mate's own span (the second
    mate's full span, overlap included); one uniform per mate decides, drawn from the batch's stream after the
    homologues. A lost mate contributes no site; when the first mate is lost the second keeps the overlap it reads.
    """
    (a1, b1), (a2, b2) = intervals
    if second_full is None:
        second_full = np.searchsorted(positions, np.maximum(start + length - r, start))

    def alt_count(lo, hi):
        own = np.where(which == 0, alt_prefix[0][hi] - alt_prefix[0][lo], alt_prefix[1][hi] - alt_prefix[1][lo])
        if donor is not None and np.any(donor != OWN):
            # A foreign fragment's k counts its donor homologue's non-deleted ALT alleles.
            sel = np.flatnonzero(donor >= 0)
            if len(sel):
                own[sel] = _donor_alt_counts(
                    lo[sel], hi[sel], donor[sel], which[sel], cohort, cohort_present=cohort_present
                )
            lib = np.flatnonzero(donor == LIBRARY_DONOR)
            if len(lib):
                rows = (contamination[2][None, :], contamination[3][None, :])
                lib_p = None if lib_present is None else lib_present[None, :, :]
                own[lib] = _donor_alt_counts(
                    lo[lib], hi[lib], np.zeros(len(lib), np.int64), which[lib], rows, cohort_present=lib_p
                )
        return own

    k = np.stack((alt_count(a1, b1), alt_count(second_full, b2)), axis=1).astype(np.float64)
    lost = g.random(k.shape) < -np.expm1(-model.reference_bias * k**model.reference_bias_power)
    a2 = np.where(lost[:, 0], second_full, a2)
    b1 = np.where(lost[:, 0], a1, b1)
    b2 = np.where(lost[:, 1], a2, b2)
    return (a1, b1), (a2, b2)


def _donor_window_alt(
    donor,
    site,
    side,
    cohort,
    library_alt,
    bounds,
    *,
    cohort_present=None,
    cohort_window_alt=None,
    donor_alt_cache=None,
):
    """int64 [n]: each donor hit's ALT alleles of its donor homologue within the reference-bias window.

    Uses precomputed window counts for the library donor (and ``cohort_window_alt`` when precomputed once per
    contig for wide windows), vectorized slice gathers (``_donor_alt_counts``) for bounded local windows, and
    gap-split (``> 64`` markers) per-donor prefix sums with optional lazy full-contig prefix caching so total
    prefix-sum work stays bounded by ``O(min(N * L, total_window_span))`` across batches and samples.
    """
    k = np.empty(len(site), dtype=np.int64)
    library = donor == LIBRARY_DONOR
    if library.any():
        k[library] = np.where(side[library] == 0, library_alt[0][site[library]], library_alt[1][site[library]])
    f_idx = np.flatnonzero(~library)
    if not len(f_idx):
        return k
    f_donor = donor[f_idx]
    f_side = side[f_idx]
    f_site = site[f_idx]
    if cohort_window_alt is not None:
        k[f_idx] = np.where(
            f_side == 0, cohort_window_alt[0][f_donor, f_site], cohort_window_alt[1][f_donor, f_site]
        ).astype(np.int64, copy=False)
        return k
    f_lo = bounds[0][f_site]
    f_hi = np.maximum(bounds[1][f_site], f_lo)
    sizes = f_hi - f_lo
    total = int(sizes.sum())
    if total == 0:
        k[f_idx] = 0
        return k
    if total <= 1_000_000:
        k[f_idx] = _donor_alt_counts(f_lo, f_hi, f_donor, f_side, cohort, cohort_present=cohort_present)
        return k
    if total <= 64 * len(f_idx):
        # Bound incidence scratch to ~1M elements per chunk for small-window batches with many hits.
        cum = np.cumsum(sizes, dtype=np.int64)
        start = 0
        n_hits = len(f_idx)
        while start < n_hits:
            limit = (int(cum[start - 1]) if start > 0 else 0) + 1_000_000
            stop = max(start + 1, int(np.searchsorted(cum, limit, side="right")))
            k[f_idx[start:stop]] = _donor_alt_counts(
                f_lo[start:stop], f_hi[start:stop], f_donor[start:stop], f_side[start:stop], cohort,
                cohort_present=cohort_present,
            )
            start = stop
        return k
    # Wide-window fallback: group by (donor, homologue) sorted by lo, splitting gaps > 64 markers and
    # promoting repeatedly scanned donors to a cached full-contig prefix sum once cumulative span reaches L.
    order = np.lexsort((f_lo, f_side, f_donor))
    s_donor = f_donor[order]
    s_side = f_side[order]
    s_lo = f_lo[order]
    s_hi = f_hi[order]
    changes = np.flatnonzero((s_donor[1:] != s_donor[:-1]) | (s_side[1:] != s_side[:-1])) + 1
    starts = np.r_[0, changes]
    stops = np.r_[changes, len(order)]
    out_sorted = np.empty(len(order), dtype=np.int64)
    for g_start, g_stop in zip(starts.tolist(), stops.tolist(), strict=True):
        row = int(s_donor[g_start])
        homologue = int(s_side[g_start])
        lo_g = s_lo[g_start:g_stop]
        hi_g = s_hi[g_start:g_stop]
        key = (row, homologue)
        if donor_alt_cache is not None:
            entries = donor_alt_cache[0]
            cached = entries.get(key)
            if cached is not None:
                if isinstance(entries, OrderedDict):
                    entries.move_to_end(key)
                else:
                    entries[key] = entries.pop(key)
                out_sorted[g_start:g_stop] = (cached[hi_g] - cached[lo_g]).astype(np.int64, copy=False)
                continue
        run_max_hi = np.maximum.accumulate(hi_g)
        splits = np.flatnonzero(lo_g[1:] > run_max_hi[:-1] + 64) + 1
        r_starts = np.r_[0, splits]
        r_stops = np.r_[splits, len(lo_g)]
        r_los = lo_g[r_starts]
        r_his = run_max_hi[r_stops - 1]
        if donor_alt_cache is not None:
            entries, seen_map = donor_alt_cache
            span_sum = int((r_his - r_los).sum())
            seen = seen_map.get(key, 0) + span_sum
            seen_map[key] = seen
            n_sites = cohort[homologue].shape[1]
            p_dtype = np.int32 if n_sites <= 2_147_483_647 else np.int64
            entry_bytes = np.dtype(p_dtype).itemsize * (n_sites + 1)
            cache_budget = int(DONOR_ALT_CACHE_BYTES)
            max_entries = cache_budget // entry_bytes if cache_budget > 0 and n_sites > 0 else 0
            if max_entries > 0 and seen >= n_sites and n_sites > 0:
                while len(entries) >= max_entries:
                    if isinstance(entries, OrderedDict):
                        evicted_key, _ = entries.popitem(last=False)
                    else:
                        evicted_key = next(iter(entries))
                        del entries[evicted_key]
                    seen_map.pop(evicted_key, None)
                alleles_full = cohort[homologue][row]
                if cohort_present is not None:
                    alleles_full = np.where(cohort_present[row, homologue], alleles_full, 0)
                prefix_full = np.empty(n_sites + 1, dtype=p_dtype)
                prefix_full[0] = 0
                np.cumsum(alleles_full, dtype=p_dtype, out=prefix_full[1:])
                entries[key] = prefix_full
                out_sorted[g_start:g_stop] = (prefix_full[hi_g] - prefix_full[lo_g]).astype(np.int64, copy=False)
                continue
        for rs, re, r_lo, r_hi in zip(r_starts.tolist(), r_stops.tolist(), r_los.tolist(), r_his.tolist(), strict=True):
            if r_hi <= r_lo:
                out_sorted[g_start + rs : g_start + re] = 0
                continue
            alleles_g = cohort[homologue][row, r_lo:r_hi]
            if cohort_present is not None:
                alleles_g = np.where(cohort_present[row, homologue, r_lo:r_hi], alleles_g, 0)
            s_dtype = np.int32 if (r_hi - r_lo) <= 2_147_483_647 else np.int64
            prefix = np.empty(r_hi - r_lo + 1, dtype=s_dtype)
            prefix[0] = 0
            np.cumsum(alleles_g, dtype=s_dtype, out=prefix[1:])
            out_sorted[g_start + rs : g_start + re] = (
                prefix[hi_g[rs:re] - r_lo] - prefix[lo_g[rs:re] - r_lo]
            ).astype(np.int64, copy=False)
    k[f_idx[order]] = out_sorted
    return k


def _long_read_lengths(model):
    """(log-mean, log-SD, minimum, maximum, expected covered bases) of the clipped lognormal read-length law."""
    return _long_read_length_params(float(model.long_read_mean_bp), float(model.long_read_length_sigma))


def _window_alt_counts(haplotype, positions, window, *, bounds=None):
    """ALT alleles of one homologue within +-window bp of each site (the site included)."""
    if bounds is None:
        lo = insertion_indices(positions, positions - window)
        hi = insertion_indices(positions, positions + window, right=True)
    else:
        lo, hi = bounds
    cumulative = np.r_[0, np.cumsum(haplotype, dtype=np.int64)]
    return cumulative[hi] - cumulative[lo]


def _long_read_sample(hap0, hap1, positions, depth, model, factor, site_factor, rng, context, present=None,
                      cohort=None, *, batch_key, contamination=None, bias_bounds=None, sample_state=None,
                      cohort_present=None, lib_present=None, cohort_window_alt=None, donor_alt_cache=None,
                      peak_window_sites=None, grid=None):
    """REF/ALT counts int64[L, 2] of one sample under the long-read sampler (module docstring), from its own stream
    (later read batches from their own: module docstring, Batches).

    present: bool [2, L] (structure) or None; a homologue's hits at its absent cells are removed. cohort: (hap0 [N, L],
    hap1 [N, L], this sample's row) for foreign reads. batch_key: (seed, sample index) of the batch streams."""
    sites = len(hap0)
    if sites == 0:
        return np.zeros((0, 2), dtype=np.int64)
    mu, sigma, f_min, f_max, covered_per_read = _long_read_lengths(model)
    mean_err = _mean_error(model) if model.reference_pull else 0.0
    width = _dropout_width(sites, model.dropout_fraction)
    lo = int(positions[0]) - f_max
    span = int(positions[-1]) + 1 - lo
    counts = np.zeros(sites, dtype=np.int64)
    alt = np.zeros(sites, dtype=np.int64)
    rate = depth * factor / (1 - width / sites) / covered_per_read
    disp = None
    target = site_factor
    if model.count_dispersion:
        disp = rng.gamma(1 / model.count_dispersion, model.count_dispersion, size=sites)
        target = disp if site_factor is None else disp * site_factor
    if grid is None:
        grid = _window_grid(positions, lo, span, f_max)
    n, windows = _window_candidates(positions, target, lo, span, f_max, rate, rng, grid=grid)
    window_alt = library_alt = bounds = None
    if model.reference_bias:
        window = int(model.reference_bias_window_bp)
        bounds = (
            (insertion_indices(positions, positions - window),
             insertion_indices(positions, positions + window, right=True))
            if bias_bounds is None
            else bias_bounds
        )
        h0_bias = np.where(present[0], hap0, 0) if present is not None else hap0
        h1_bias = np.where(present[1], hap1, 0) if present is not None else hap1
        window_alt = (
            _window_alt_counts(h0_bias, positions, window, bounds=bounds),
            _window_alt_counts(h1_bias, positions, window, bounds=bounds),
        )
        if contamination is not None:
            d0_bias = np.where(lib_present[0], contamination[2], 0) if lib_present is not None else contamination[2]
            d1_bias = np.where(lib_present[1], contamination[3], 0) if lib_present is not None else contamination[3]
            library_alt = (
                _window_alt_counts(d0_bias, positions, window, bounds=bounds),
                _window_alt_counts(d1_bias, positions, window, bounds=bounds),
            )
    if donor_alt_cache is None and cohort_window_alt is None and window_alt is not None and model.foreign_read_share:
        donor_alt_cache = (OrderedDict(), {})
    size_b = _batch_size(covered_per_read, sites, span, positions=positions, peak_window_sites=peak_window_sites)
    for g, m, start, envelope in _batches(rng, n, size_b, batch_key, **windows):
        if start is None:
            start = lo + g.integers(0, span, size=m)
        length = np.clip(np.rint(np.exp(g.normal(mu, sigma, size=m))), f_min, f_max).astype(np.int64)
        which = g.integers(0, 2, size=m)
        quality = np.clip(g.normal(model.read_quality_mean, model.read_quality_sd, size=m), READ_QUALITY_MIN,
                          READ_QUALITY_MAX)
        error = 10.0 ** (-quality / 10)
        # A foreign read takes a uniform other sample's homologue (which), or the contaminated library's donor;
        # drawn only when a share is positive (_read_donors).
        donor = _read_donors(g, m, which, model, cohort, contamination)
        mismapped = None
        if model.chimera_share:
            start, length, which, error, donor, envelope, mismapped = _chimera_split(
                g, start, length, which, error, donor, envelope, model, lo, span, windows)
            m = len(start)
        first = _read_columns(positions, start, grid)
        stop = _read_columns(positions, start + length, grid)
        keep_idx = np.flatnonzero(stop > first)
        if not len(keep_idx):
            continue
        f_k = first[keep_idx]
        sz_k = stop[keep_idx] - f_k
        mark = g.random(m) if target is not None else None
        max_inc = max(1, int(READ_BATCH_INCIDENCES))
        has_mismap = bool(mismapped is not None and mismapped.any())
        substitution = model.substitution_share

        def _emit_lr_hits(site, read, *, mismap_rng=None) -> None:
            if mark is not None:
                retained = mark[read] < target[site] / envelope[read]
                site, read = site[retained], read[retained]
                del retained
            owner = which[read]
            donor_at_hit = None if donor is None else donor[read]
            here = _filter_present_hits(site, owner, donor_at_hit, present, cohort_present, lib_present)
            if here is not None:
                site, read, owner = site[here], read[here], owner[here]
                del here
            if not len(site):
                return
            allele = np.where(owner == 0, hap0[site], hap1[site]).astype(np.int64)
            foreign = None
            if donor is not None:
                foreign = donor[read] != OWN
                if foreign.any():
                    allele[foreign] = _donor_alleles(
                        donor[read][foreign], site[foreign], owner[foreign], cohort, contamination,
                        cohort_present=cohort_present, lib_present=lib_present,
                    )[0]
            if has_mismap:
                # A mismapped chimeric segment reports its own locus' alleles at the partner's sites: unrelated to the
                # local genotype, drawn as its source homologue's allele (its own, or its donor's) at a uniform other site.
                moved = mismapped[read]
                g_m = g if mismap_rng is None else mismap_rng
                other_s = g_m.integers(0, sites, size=int(moved.sum()))
                allele[moved] = np.where(owner[moved] == 0, hap0[other_s], hap1[other_s])
                if foreign is not None and (moved & foreign).any():
                    both = moved & foreign
                    allele[both] = _donor_alleles(
                        donor[read][both], other_s[foreign[moved]], owner[both], cohort, contamination,
                        cohort_present=cohort_present, lib_present=lib_present,
                    )[0]
            donor_hits = None if foreign is None else (donor[read][foreign], foreign)
            e = error[read]
            del read
            lost = 1 - (1 - e * (1 - substitution) / 2) * (1 - e * substitution * 2 / 3)
            other = e * substitution / 3
            if model.reference_pull:
                pull = np.minimum(1.0, model.reference_pull * e / mean_err)
                other = np.where(allele == 1, 1 - (1 - other) * (1 - pull), other)
            if window_alt is not None:
                k = np.where(owner == 0, window_alt[0][site], window_alt[1][site])
                if donor_hits is not None and donor_hits[1].any():
                    k = k.copy()
                    k[donor_hits[1]] = _donor_window_alt(
                        donor_hits[0], site[donor_hits[1]], owner[donor_hits[1]],
                        cohort, library_alt, bounds, cohort_present=cohort_present,
                        cohort_window_alt=cohort_window_alt, donor_alt_cache=donor_alt_cache,
                    )
                lost = 1 - (1 - lost) * np.exp(-model.reference_bias * k.astype(np.float64) ** model.reference_bias_power)
            if context is not None:
                extending, strength = context
                at = (extending[site] >= 0) & (allele == extending[site])
                indel = np.where(at, np.minimum(1.0, e * (1 - substitution) * model.context_factor * strength[site]), 0.0)
                survive = 1 - indel * (1 - model.context_convert)
                lost = 1 - (1 - lost) * survive
                if model.context_convert:
                    # Mutually exclusive outcomes of one indel. Conditional on surviving the loss,
                    # conversion has probability i*c/(1-i*(1-c)). At i=1 all survivors convert.
                    convert = indel * model.context_convert
                    convert /= (1 - indel) + convert
                    other = 1 - (1 - other) * (1 - convert)
            u = g.random(len(site))
            dropped = u < lost
            flipped = ~dropped & (u < lost + (1 - lost) * other)
            allele[flipped] ^= 1
            site, allele = site[~dropped], allele[~dropped]
            _accumulate_counts(counts, site)
            _accumulate_counts(alt, site, allele)

        if int(sz_k.sum()) <= max_inc:
            site, src = _expand_intervals(f_k, sz_k)
            _emit_lr_hits(site, keep_idx[src])
            del site, src
        else:
            if has_mismap:
                # Preserve exact un-sub-batched RNG draw order: all mismapped site draws before base-call uniforms.
                mismap_rng = _clone_rng(g)
                total_kept = 0
                for site, read_sub in _iter_interval_chunks(keep_idx, f_k, sz_k, max_inc):
                    if mark is not None:
                        retained = mark[read_sub] < target[site] / envelope[read_sub]
                        site, read_sub = site[retained], read_sub[retained]
                    owner = which[read_sub]
                    donor_at_hit = None if donor is None else donor[read_sub]
                    here = _filter_present_hits(site, owner, donor_at_hit, present, cohort_present, lib_present)
                    if here is not None:
                        read_sub = read_sub[here]
                    if len(read_sub):
                        total_kept += len(read_sub)
                        n_mov = int(mismapped[read_sub].sum())
                        if n_mov:
                            _advance_integers(g, sites, n_mov)
                if total_kept == 0:
                    continue
            else:
                mismap_rng = None
            for site, read_sub in _iter_interval_chunks(keep_idx, f_k, sz_k, max_inc):
                _emit_lr_hits(site, read_sub, mismap_rng=mismap_rng)
    _apply_dropout(counts, alt, width, rng, sample_state, disp, dropout_key=batch_key)
    return np.stack((counts - alt, alt), axis=-1).astype(np.int64, copy=False)
