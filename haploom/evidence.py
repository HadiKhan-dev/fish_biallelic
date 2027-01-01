"""Dosage evidence and original, retained and discovery marker coordinates.

An assessment stores the low-dimensional fit. A consumer requests only the
likelihood tile it needs, on the same raw observations. Library flags only
act through founder weights. The original sample axis never changes.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import expit, logit, logsumexp, xlogy

from .dosages import cohort, exclusion_groups
from .library_overlap import LibraryEvidence
from .emissions import ReadFit, emissions
from .observation_law import _integrate, _project, _redraw
from .read_dependence import ReadDependence
from .sample_quality import SampleQuality
from .site_quality import SiteQuality

# Require five observed reads for discovery, as in the 4.58 support rule.
# This is independent of sample count. Lower depths stay on the kept axis.
_MINIMUM_READS = 5


@dataclass(frozen=True)
class EvidenceTile:
    """Evidence at retained markers, in sample and requested site order.

    original indexes the pre-QC marker axis. AD has signed REF and ALT
    components. observed marks complete positive depth. The log likelihoods
    have a third axis in ALT dosage order 0,1,2. The founder view omits
    zero-weight rows by making them neutral. Background is the sample's
    leave-one-out nuisance dosage law, not a second observation.
    With ordered=True, heterozygote_skew gives s per cell. For one
    representative read from the first copy, the ordered 01 (REF, ALT)
    and 10 likelihoods are the founder heterozygote likelihood times
    1+s and 1-s respectively, before genotype outliers.
    """
    original: np.ndarray
    ad: np.ndarray
    observed: np.ndarray
    log_likelihoods: np.ndarray
    founder: np.ndarray
    background: np.ndarray
    coding: np.ndarray  # Ordered bases and index of the omitted calibration stretch.
    heterozygote_skew: np.ndarray | None = None


@dataclass(frozen=True)
class _TileReads:
    """Owned inputs to one likelihood calculation, independent of the open reader."""

    original: np.ndarray
    ad: np.ndarray
    coding: np.ndarray
    fit: ReadFit
    clean: np.ndarray
    extra: np.ndarray | None
    precision: LibraryEvidence | None = None

    def compact(self):
        # Each direction table is indexed by omitted genomic window and
        # base pair. Move only the requested entries across a process pipe.
        # Keep the REF/ALT sign, including for repeated or reordered sites.
        code = self.coding
        models = self.fit.models
        if any(m.direction is not None for m in models):
            keys = np.abs(code) - 1
            models = tuple(replace(m, direction=m.direction[keys]) if m.direction is not None else m
                           for m in models)
            code = np.sign(code)*np.arange(1, len(code)+1)
        fit = replace(self.fit, models=models, diagnostics={})
        return replace(self, coding=code, fit=fit)

    def emit(self, ordered):
        return self.project(ordered)[0]

    def project(self, ordered):
        """Keep the calibration inputs only while discovery can resplit the rows."""
        skew = np.empty(self.ad.shape[:2]) if ordered else None
        gl, seen, founder, _, loo, basis = _laws(self.ad, self.fit, self.clean, exclude=True,
                                                coding=self.coding, skew_out=skew, extra_weight=self.extra,
                                                precision=self.precision)
        return EvidenceTile(self.original, self.ad, seen, gl, founder, loo, self.coding, skew), basis


@dataclass(frozen=True)
class _MarkerBasis:
    """Read evidence before borrowing any marker-specific signal across libraries."""

    raw: np.ndarray
    founder: np.ndarray
    skew: np.ndarray | None
    scale: np.ndarray
    clean: np.ndarray
    incidence: float
    precision: LibraryEvidence | None = None

    def comparisons(self, frequencies):
        # One fitted genotype distribution for both marker hypotheses.
        # Multiplying separately refitted leave-one-out predictions here
        # charges only the clean law for estimation. At one read that can
        # make an ordinary balanced marker look systematically discordant.
        ratio = self.scale + _project(self.raw, frequencies)
        # With probability 1-w this library has the uninformative count
        # law U under either hypothesis. Its contribution relative to U
        # is therefore (1-w) + w M/U. This is continuous down to w=0.
        weights = self.clean
        with np.errstate(divide="ignore"):
            votes = np.logaddexp(np.log1p(-weights), np.log(weights) + ratio.T)
        return np.ascontiguousarray(votes)

    def apply(self, frequencies, background, *, held=()):
        votes = self.comparisons(frequencies)
        # A held library can use its own counts, but cannot influence
        # the marker response of a training row or another held library.
        votes[:, held] = 0.
        weight, components = _weights(self.precision, len(self.clean))
        _integrate(votes, np.empty(0), self.incidence, weight, *exclusion_groups(len(weight), components))
        # After observing this library's counts the uninformative share
        # is e U / ((1-e) M + e U). Keep the sign on the informative part.
        # Only the recipient's prediction uses that library's exclusion.
        gap = _project(self.raw, background)
        weight = expit(logit(votes.T) - (self.scale + gap))
        center = gap if self.founder is self.raw else _project(self.founder, background)
        return _redraw(self.founder, center[..., None], weight, self.skew)


@dataclass(frozen=True)
class Assessment:
    """One chromosome's fitted evidence.

    positions_bp, site decisions and export totals use the original axis.
    kept contains increasing zero-based indices into that axis. discovery,
    effective depth, observed sample mass, information (nats per active sample), frequencies and physical
    positions selected by kept align with the retained markers. Gaps in
    Morgans and fallback bp have one fewer element. A common allele is
    available only for r5-only strict majorities, with -1 otherwise.
    """
    input_id: str
    contig: str
    samples: tuple[str, ...]
    positions_bp: np.ndarray
    sites: SiteQuality
    libraries: SampleQuality | None
    sharing: ReadDependence | None
    fit: ReadFit
    kept: np.ndarray
    intervals_morgans: np.ndarray
    fallback_bp: np.ndarray
    discovery: np.ndarray
    depth: np.ndarray
    observed_samples: np.ndarray
    information: np.ndarray
    frequencies: np.ndarray
    common: np.ndarray
    ref_total: np.ndarray
    alt_total: np.ndarray
    source: np.ndarray
    precision: LibraryEvidence | None = None
    input_totals: np.ndarray | None = None  # [depth, samples] before measurement weighting

    @property
    def clean(self):
        return clean_weights(self.libraries, len(self.samples))

    def tile(self, reader, start, stop, *, ordered=False):
        """Read [start,stop) on the kept axis. Cost is bounded by tile width.

        Supply this assessment's open observation reader. The result owns
        its data and may outlive that reader. Raw cell likelihoods use no
        sign estimate borrowed from the scored sample or its neighbours.
        """
        if not 0 <= start <= stop <= len(self.kept):
            raise IndexError("invalid retained interval")
        return self._read(reader, self.kept[start:stop].copy()).emit(ordered)

    def gather(self, reader, indices, *, ordered=False):
        """Read a vector of zero-based retained markers, preserving order and repeats.

        The caller bounds the length of the request. One sparse read visits
        each touched checkpoint chunk once, regardless of marker spacing.
        """
        at = np.asarray(indices)
        if at.ndim != 1 or at.size and (at.dtype.kind not in "iu" or at.min() < 0 or at.max() >= len(self.kept)):
            raise IndexError("invalid retained site indices")
        return self._read(reader, self.kept[at.astype(np.intp, copy=False)]).emit(ordered)

    def _read(self, reader, original):
        if reader.input_id != self.input_id or reader.contig != self.contig or reader.samples != self.samples:
            raise ValueError("observation source differs from the fitted evidence")
        ad = reader.read("ad", sites=original)
        coding = self.fit.coding(reader.read("ref", sites=original), reader.read("alt", sites=original),
                                 self.positions_bp[original])
        return _TileReads(original, ad, coding, self.fit, self.clean, self.sites.weights(original), self.precision)

    def predict(self, ad, *, coding=None, original=None):
        """Log probabilities of ALT dosage for each individual at supplied sites.

        Pass tile.coding and tile.original to use calibrated directions
        and regional weights at known sites. For new unlocated sites
        there is no neighbourhood evidence from this chromosome. Predict each
        row separately, removing its own effect from both the background
        and evidence on heterozygote orientation. A missing observation
        returns the background. Predictions share peer data and must never
        be multiplied to fit a joint genotype or founder configuration.
        """
        weight = self.sites.weights(original) if original is not None else None
        _, _, _, _, prior, _ = _laws(ad, self.fit, self.clean, exclude=True, coding=coding,
                                    extra_weight=weight, precision=self.precision)
        conditional, _ = emissions(ad, self.fit, coding=coding, extra_weight=weight, precision=self.precision)
        conditional += np.log(prior)
        return conditional - logsumexp(conditional, axis=2, keepdims=True)

    def restore(self, values, *, missing):
        """Restore an array ending in the kept site axis with explicit missing values."""
        values = np.asarray(values)
        if not values.ndim or values.shape[-1] != len(self.kept):
            raise ValueError("the final axis must match the retained sites")
        dtype = np.result_type(values.dtype, np.asarray(missing).dtype)
        out = np.full((*values.shape[:-1], len(self.positions_bp)), missing, dtype=dtype)
        out[..., self.kept] = values
        return out


def clean_weights(libraries, samples):
    return np.ones(samples) if libraries is None else libraries.clean_weight


def _weights(precision, n):
    if precision is None:
        return np.ones(n), None
    return np.require(precision.weight, requirements=("C", "W")), precision.component


def _laws(ad, fit, clean, *, exclude, coding=None, skew_out=None, extra_weight=None, factors=None,
          precision=None):
    # An estimated sign from other libraries is useful for a single-cell
    # prediction. Multiplying those conditional scores reuses the same AD,
    # and an estimated background can contain the omitted row indirectly.
    incidence = fit.marker_incidence if fit is not None else 0.
    scale = np.empty(ad.shape[:2]) if factors is not None or (exclude and incidence > 0.) else None
    log_gl, seen = emissions(ad, fit, independent=True, coding=coding, skew_out=skew_out,
                             extra_weight=extra_weight, count_scale=scale)
    founder = log_gl
    down = clean < 1
    if np.any(down):
        founder = log_gl.copy()
        w = clean[down, None, None]
        selected = log_gl[down]
        normalized = selected - logsumexp(selected, axis=2, keepdims=True)
        # Clean support mixes the normalized likelihood with the neutral
        # law. The r5 recount uses fractional case weights separately.
        with np.errstate(divide="ignore", under="ignore"):
            own = np.log(w) + normalized
            mixed = np.logaddexp(own, np.log((1 - w) / 3))
            if skew_out is not None:
                # Only the clean part carries information about the first copy.
                skew_out[down] *= np.exp(own[..., 1] - mixed[..., 1])
        founder[down] = mixed - mixed.max(axis=2, keepdims=True)
    weight, components = _weights(precision, len(clean))
    frequencies, loo = cohort(founder, seen, weight, leave_one_out=exclude, components=components)
    basis = None
    if scale is not None:
        scale[~seen] = 0.
        basis = _MarkerBasis(log_gl, founder, None if skew_out is None else skew_out.copy(),
                             scale, clean, incidence, precision)
        if factors is not None:
            _integrate(basis.comparisons(frequencies), factors, 0., weight,
                       *exclusion_groups(len(weight), components))
        else:
            founder, adjusted = basis.apply(frequencies, loo)
            if skew_out is not None:
                skew_out[:] = adjusted
    return log_gl, seen, founder, frequencies, loo, basis


def site_support(ad, fit, clean, active_weight, *, coding=None, extra_weight=None, factors=None, precision=None):
    """Return depth, repeatable information, cohort frequencies and coverage.

    Draw one active person by clean weight, then two independent dosages
    from that person's posterior. Their joint law is a weighted mean of
    outer products. A missing observation contributes the cohort mean to
    both draws, hence no covariance. Perfect dosage resolution gives the
    full genotype entropy. Identical posteriors give zero information.
    """
    gl, seen, _, q, _, _ = _laws(ad, fit, clean, exclude=False, coding=coding,
                              extra_weight=extra_weight, factors=factors, precision=precision)
    weight, _ = _weights(precision, len(clean))
    coverage = seen*weight[:, None]
    depth = np.einsum("ij,ijk->j", coverage, ad)
    w = coverage*clean[:, None] / (active_weight or 1.)
    with np.errstate(under="ignore"):
        np.exp(gl, out=gl)
        gl *= q
        gl /= gl.sum(axis=2, keepdims=True)
        total = w.sum(axis=0)
        mean = np.einsum("ij,ijk->jk", w, gl)
        mean /= np.where(total > 0, total, 1.)[:, None]
        joint = np.einsum("ij,ijk,ijl->jkl", w, gl, gl)
        missing = np.maximum(0., 1.-total)
        joint += (missing[:, None]*mean)[:, :, None]*mean[:, None, :]
        info = xlogy(joint, joint).sum(axis=(1,2)) - 2*xlogy(mean, mean).sum(axis=1)
    # Entropy cancellation near zero has absolute error below this scale.
    info[(info < 1e-12) | (np.count_nonzero(w, axis=0) < 2)] = 0.
    return depth, info, q, coverage.sum(axis=0)


def discovery_support(depth, information):
    """The depth ramp interpolates the first threshold-width of eligible sites."""
    discovery = depth >= _MINIMUM_READS
    t = np.clip((depth - (_MINIMUM_READS - 1)) / _MINIMUM_READS, 0., 1.)
    return discovery, information * (t*t*(3-2*t))


def export_counts(sites, positions, count):
    """Strict majority of evidence on r5-only removals in the founder view.

    These counts belong to export. A tie stays unresolved. Source carries
    the distinction between read totals, called alleles and no request.
    """
    ref, alt = np.zeros((2, len(positions)), np.int64)
    common = np.full(len(positions), -1, np.int8)
    source = np.full(len(positions), "", dtype="U2")
    if "r5" in sites.applied_rules:
        only = sites.rule_bits == (1 << 5)
        if only.any():
            ref[only], alt[only], source[only] = count(positions[only])
            common[ref > alt] = 0
            common[alt > ref] = 1
    return common, ref, alt, source
