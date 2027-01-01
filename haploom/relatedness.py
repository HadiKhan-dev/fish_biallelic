"""Genome-wide family inference on one ordered axis of assessed observations."""

from dataclasses import dataclass, replace

import numpy as np

from .family_axis import support_units
from .family_model import FamilyModel, FamilySteps
from .family_sites import FamilySites, select_sites, space_libraries
from .family_sources import SourceFit, fit_sources, frequency_weight
from .kinship import FamilyFit, fit_families
from .observation_law import observation_law
from .working_rate import WorkingRate, estimate_rate


@dataclass(frozen=True)
class Relatedness(FamilyFit):
    """Family and parent rows index the input sample order.

    profile_index identifies the shared measurements behind the IDs.
    parent_profile stores a sampled measurement even when several IDs
    could occupy that slot. Only a unique name can appear in parents.
    Each profile contributes once to the search and working map.
    """

    samples: tuple[str, ...]
    contigs: tuple[str, ...]
    sites: tuple[FamilySites, ...]
    sources: SourceFit
    rate: WorkingRate
    ranges: np.ndarray
    weights: np.ndarray
    profile_index: np.ndarray
    parent_profile: np.ndarray
    frequency_weight: float | None = None
    pilot: dict | None = None


def _centered(logs):
    """Make a dosage-independent likelihood exactly neutral for every family calculation."""
    values = logs - logs.max(axis=2, keepdims=True)
    # At unit likelihood a few rounded log mixtures can leave a spurious
    # contrast. Use the source fit's 32-epsilon allowance for one cell.
    values[values.min(axis=2) >= -32*np.finfo(float).eps] = 0.
    return values


def _same_transmission(left, right, p, cost):
    """Challenge one proposed shared profile against two full siblings.

    A sibling pair shares zero, one or two parental copies with weights
    1/4, 1/2, 1/4. Marginalize the transmitted alleles at the same
    empirical marker frequency for all three terms. This is a composite
    contrast for deciding resolution, never a family likelihood term.
    """
    x, y = np.exp(left), np.exp(right)
    q = 1.-p

    def gametes(z):
        return q*z[:, 0]+p*z[:, 1], q*z[:, 1]+p*z[:, 2]

    r, s = gametes(x)
    u, v = gametes(y)
    zero = (q*r+p*s)*(q*u+p*v)
    one = q*r*u+p*s*v
    r, s = gametes(x*y)
    both = q*r+p*s
    # A vanishing common likelihood cannot establish one role.
    return bool(np.all(both > 0.) and (np.log(4.*both)-np.log(zero+2.*one+both)).sum() > cost)


def _cross_evidence(ad, group, groups):
    """Accumulate allele discordance without storing an extra marker axis.

    Compare each measurement to the other measurements in its proposed
    profile. Include measured zero depths. Missing AD supplies no trial.
    Five quadratic products suffice for both exposure-normalized
    contrasts and their joint uncertainty once the totals are known.
    """
    seen = (ad >= 0).all(2)
    x = np.where(seen[..., None], ad, 0).astype(float)
    u = x.sum(2)
    a, b = x.transpose(2, 0, 1)
    # Count pairs *within* each readout before averaging over its
    # partners. Cross-products between dependent measurements would
    # make an additional repeat look like a change of heterozygosity.
    row = np.stack((a, b, a*b, u*(u-1.), seen), axis=2)
    total = np.zeros((groups, *row.shape[1:]))
    np.add.at(total, group, row)
    other = total[group]-row
    peers = other[:, :, 4]
    other[:, :, :4] /= np.maximum(1., peers[:, :, None])
    c, d, cd, pairs, _ = other.transpose(2, 0, 1)
    omit = ~seen | (peers < 1)
    terms = np.stack((a*b, cd, a*d+b*c, u*(u-1.), pairs), axis=2)
    terms[omit] = 0.
    depth = np.stack((u, c+d), axis=2)
    depth[omit] = 0.
    return depth.sum(1), terms.sum(1), terms.transpose(0, 2, 1) @ terms


def _opposition(exposure, products, gram):
    """One-sided count opposition and two-sided allelic balance.

    For totals X,Y, the negative product of (Y REF_x − X REF_y)
    with its ALT counterpart has nonpositive mean under equal allele
    fractions with independent Poisson channels, even with shared
    draws. The second contrast compares REF×ALT per within-library
    read pair. Remove its contribution from the first using the joint
    second moment. This is a working score, not a calibrated p-value.
    """
    def divide(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0.)

    def dot(x, y):
        return np.einsum("ni,ni->n", x, y)

    def unit(x):
        u = np.einsum("nij,nj->ni", gram, x)
        scale = dot(x, u)
        # Suppress a null direction lost to cancellation in the Gram
        # matrix, e.g. two aliases with exactly the same depth at all sites.
        noise = 64*np.finfo(float).eps*np.einsum("ni,nij,nj->n", abs(x), gram, abs(x))
        norm = np.sqrt(np.where(scale > noise, scale, 0.))
        return x*divide(np.ones(len(x)), norm)[:, None]

    a, b, _, d, e = products.T
    p = divide(a+b, d+e)
    zero = np.zeros_like(p)
    balance = unit(np.column_stack((e, -d, zero, -e*p, d*p)))
    x, y = exposure.T
    diff = np.column_stack((-y*y, -x*x, x*y, zero, zero))
    shared = np.einsum("ni,nij,nj->n", balance, gram, diff)
    residual = unit(diff-shared[:, None]*balance)
    return .5*(dot(balance, products)**2 + np.maximum(0., dot(residual, products))**2)


def _verify_roles(groups, pattern, panels, counts, n):
    """Test every provisional nonidentical role over all retained markers."""
    from functools import partial
    from math import log

    provisional = [g for _, g in groups if np.any(pattern[g] != pattern[g[0]])]
    if not provisional:
        return groups
    members = np.concatenate(provisional)
    group = np.repeat(np.arange(len(provisional)), list(map(len, provisional)))
    measure = partial(_cross_evidence, group=group, groups=len(provisional))
    totals = [np.zeros(shape) for shape in ((len(members), 2), (len(members), 5), (len(members), 5, 5))]
    for name, axis in panels.items():
        for part in counts(name, axis.report["retained"], members, measure):
            for dest, result in zip(totals, part, strict=True):
                dest += result
    # One check per measured profile. Disagreement does not tell us
    # which name or relative is right. Do not fuse a contested group.
    contested = _opposition(*totals) > log(n)
    omit = {provisional[i][0] for i in group[contested]}
    return [(k, g) for k, g in groups if k not in omit]


def _comparison_space(n, markers):
    # Two allele/read channels, gamete likelihoods and the active row.
    return (128 << 10) + 384*markers + 128*n


def _resolve(parts, panels, profile, identical, map_jobs, counts):
    """One family role for technically linked, inseparable observations.

    Start with the exact QC measurement axis. Only other profiles with
    identical signed whole-input counts or a common overlap component at a
    strict majority of panel markers can compete for a shared role.
    No link from ordinary genetic similarity alone. In a chain of
    ambiguous contacts share only identical closed neighbourhoods.
    """
    from hashlib import blake2b
    from math import log, log1p

    rows, back = np.unique(profile, return_inverse=True)
    n = len(rows)
    if not parts:
        return np.empty((len(profile), 0, 3)), profile
    raw = np.concatenate([x for x, _ in parts], axis=1)
    # A full sibling receives at least one quarter of the identical
    # likelihood. No marker can supply more than log(4) nats.
    price = log1p(n*(n-1)//2)
    if n < 2 or raw.shape[1]*log(4.) <= price or any(p is None for _, p in parts):
        return raw, profile
    lengths = np.array([x.shape[1] for x, _ in parts], np.int64)
    components = [p.component[rows] for _, p in parts]
    frequency = np.concatenate([s.frequency for s in panels.values()])

    def digest(row):
        return blake2b(row, digest_size=16).digest()

    # Linear resident index. A dense component may require pairwise
    # work, but each worker holds only one comparison at a time.
    pattern = identical[rows]
    linked = np.bincount(pattern, minlength=len(profile))[pattern] > 1
    for group in components:
        linked |= np.bincount(group, minlength=len(profile))[group] > 1
    candidates = np.flatnonzero(linked)
    if not len(candidates):
        return raw, profile

    def neighbourhood(i):
        shared = np.zeros(len(candidates), np.int64)
        for length, group in zip(lengths, components, strict=True):
            shared += length*(group[candidates] == group[i])
        eligible = (2*shared > raw.shape[1]) | (pattern[candidates] == pattern[i])
        group = [j for j in candidates[eligible] if i == j or _same_transmission(
            raw[rows[i]], raw[rows[j]], frequency, price)]
        return digest(np.asarray(group, np.int64))

    scratch = _comparison_space(n, raw.shape[1])
    labels = (map(neighbourhood, candidates) if map_jobs is None else
              map_jobs(neighbourhood, candidates, scratch=scratch))
    names = {}
    slots = np.arange(n)
    for i, key in zip(candidates, labels, strict=True):
        slots[i] = names.setdefault(key, i)
    # One conditional law per role. Use the relative measurement
    # precisions, never more than one transmission from a shared profile.
    size = np.bincount(slots, minlength=n)
    groups = [(rows[k], rows[slots == k]) for k in np.flatnonzero(size > 1)]
    groups = _verify_roles(groups, identical, panels, counts, n)
    result = rows.copy()
    for label, members in groups:
        result[np.searchsorted(rows, members)] = label
    start = 0
    for length, (_, evidence) in zip(lengths, parts, strict=True):
        stop = start+length
        for label, members in groups:
            w = evidence.weight[members]
            law = np.zeros((length, 3))
            for i, power in zip(members, w/max(1., w.sum()), strict=True):
                law += power*raw[i, start:stop]
            raw[label, start:stop] = law-law.max(axis=1, keepdims=True)
        start = stop
    return raw, result[back.ravel()]


def _refine(current, labels):
    """Two IDs must agree across every separately assessed chromosome."""
    if current is None or np.array_equal(current, labels):
        return labels
    groups = {}
    return np.fromiter((groups.setdefault(key, i) for i, key in enumerate(zip(current, labels))),
                       np.int64, count=len(labels))


def _evidence(assessments, tiles, rate, outlier, misread, map_jobs=None, counts=None):
    """Project one QC assessment at a time onto the common family axis.

    Release the input before loading the next chromosome. The packed GLs
    and their concatenation fit in the two cell arrays already charged
    for the subsequent family model. Empty scaffolds keep their identity.
    """
    def project(tile):
        logs = observation_law(tile.log_likelihoods, tile.background, outlier=outlier,
                               misread=misread).log_likelihood
        return tile.original, _centered(logs)

    def collect(fit, panel):
        length = len(panel.indices)
        data = np.empty((len(samples), length, 3))
        original = fit.kept[panel.indices]
        offset = 0
        for source, logs in tiles(fit, panel.indices, project):
            end = offset + len(source)
            if (logs.shape != (len(samples), end-offset, 3)
                    or not np.array_equal(source, original[offset:end])):
                raise ValueError("evidence tile does not match the selected family axis")
            data[:, offset:end] = logs
            offset = end
        if offset != length:
            raise ValueError("incomplete family evidence")
        space_libraries(data, panel, fit.sharing)
        return data, fit.precision

    samples = profile = identical = None
    axes, parts = {}, []
    for fit in assessments:
        if fit.contig in axes:
            raise ValueError("expected one assessment per configured chromosome")
        if samples is None:
            samples = fit.samples
        if fit.samples != samples:
            raise ValueError("family evidence requires identical ordered samples across chromosomes")
        p = fit.precision
        source = np.arange(len(samples)) if p is None else p.source
        profile = _refine(profile, source)
        identical = _refine(identical, source if p is None or p.identical is None else p.identical)
        panel = select_sites(fit, fallback_cm_per_mb=rate)
        axes[fit.contig] = panel
        if len(panel.indices):
            parts.append(collect(fit, panel))
        del fit
    if not axes:
        raise ValueError("expected one assessment per configured chromosome")
    sites = tuple(axes.values())
    raw, profile = _resolve(parts, axes, profile, identical, map_jobs, counts)
    return samples, tuple(axes), sites, raw, profile


def _restore(fit, sources, profile, rows, keep_laws):
    """Return each ID's result without inventing a relative or picking a name."""
    slots = fit.parents.copy()
    sampled = slots >= 0
    slots[sampled] = rows[slots[sampled]]
    if not keep_laws:
        sources = replace(sources, laws=None)
    if len(rows) == len(profile):
        return fit, sources, slots

    inverse = np.searchsorted(rows, profile)
    names = slots.copy()
    copies = np.bincount(profile, minlength=len(profile))
    names[sampled & (copies[slots] > 1)] = -1
    family = fit.family_of[inverse]
    members = tuple(np.split(np.argsort(family, kind="stable"), np.cumsum(np.bincount(family))[:-1]))
    fit = replace(fit, family_of=family, members=members, parents=names, support=fit.support[inverse])
    laws = sources.laws
    if laws is not None:
        # Direct numerical callers can inspect the fitted marginals.
        # Managed products keep only the compact source summaries.
        child = laws.child[inverse]
        laws = replace(laws, child=child, sampled=child if laws.sampled is laws.child else laws.sampled[inverse],
                       composition=None if laws.composition is None else laws.composition[inverse],
                       log_sampled_type=None if laws.log_sampled_type is None else laws.log_sampled_type[inverse])
    sources = replace(sources, laws=laws, shares=sources.shares[inverse], stationary=sources.stationary[inverse])
    return fit, sources, slots


def fit_relatedness(assessments, tiles, genetic_map, *, outlier, misread,
                    populations=1, rate_estimate="veto", map_jobs=None, cache_bytes=0,
                    allele_order=None) -> Relatedness:
    """Infer families from all configured chromosomes, including later exclusions.

    tiles(contig, retained_indices) yields selected EvidenceTiles in order.
    The observation pilot is upstream. A conditioned prediction is never
    multiplied across samples in this joint fit.
    """
    def projected(fit, indices, transform):
        return map(transform, tiles(fit.contig, indices))

    def counts(name, length, rows, measure):
        from .records import _COLS

        for first in range(0, length, _COLS):
            indices = np.arange(first, min(length, first+_COLS))
            for tile in tiles(name, indices):
                yield measure(tile.ad[rows])

    return _fit_selected(assessments, projected, genetic_map, outlier=outlier, misread=misread, counts=counts,
                         populations=populations, rate_estimate=rate_estimate, map_jobs=map_jobs,
                         cache_bytes=cache_bytes, allele_order=allele_order)


def _fit_selected(assessments, tiles, genetic_map, *, outlier, misread,
                  populations, rate_estimate, map_jobs, cache_bytes, allele_order, reserve_links=None,
                  progress=None, keep_laws=True, counts=None):
    samples, contigs, sites, raw, profile = _evidence(
        assessments, tiles, genetic_map._fallback_cm_per_mb, outlier, misread, map_jobs, counts)
    rows = np.unique(profile)
    if len(rows) < len(samples):
        raw = raw[rows]
    lengths = tuple(len(s.indices) for s in sites)
    intervals = np.empty(sum(lengths))
    start = 0
    for panel, length in zip(sites, lengths, strict=True):
        if length:
            intervals[start] = np.inf
            intervals[start+1:start+length] = panel.intervals_morgans
            start += length
    bp = np.concatenate([s.positions_bp for s in sites])
    frequency = np.concatenate([s.frequency for s in sites])
    # A chromosome start resets ancestry. It adds no artificial support length.
    ranges, weights = support_units(np.cumsum(np.where(np.isinf(intervals), 0., intervals)))
    # Two-source transmission uses the two fitted frequency columns
    # directly. Only a pooled founder prior needs the covariance estimate.
    progress = progress or FamilySteps()
    retention = None
    if populations == 1:
        retention = progress.finish("retention", frequency_weight, raw, map_jobs=map_jobs)
        frequency = .5 + retention * (frequency - .5)
    sources = fit_sources(raw, frequency, intervals, ranges, populations=populations,
                          map_jobs=map_jobs, progress=progress)
    model = FamilyModel(sources.laws, ranges, map_jobs=map_jobs, cache_bytes=cache_bytes)
    flip = None if allele_order is None else np.concatenate([
        allele_order(contig, panel.indices) for contig, panel in zip(contigs, sites, strict=True)])

    def measure(of, parents, members):
        def slot_law(f, lo, hi):
            return model.slot_law(model.samples + f, parents[f], lo, hi)

        # Resolve the shared class reductions before parallel rate jobs.
        for f, group in enumerate(members):
            if len(group) > 1:
                model.class_probabilities(model.samples + f, parents[f])
        return estimate_rate(bp, lengths, raw, of, parents, contigs, genetic_map,
                             rate_estimate=rate_estimate, slot_law=slot_law, map_jobs=map_jobs,
                             allele_flip=flip)

    fit = fit_families(model, weights=weights, allele_flip=flip, reserve_links=reserve_links,
                       measure_rate=measure, progress=progress)
    rate = progress.values["rate"]
    fit, sources, slots = _restore(fit, sources, profile, rows, keep_laws)
    return Relatedness(**vars(fit), samples=samples, contigs=contigs, sites=sites, sources=sources, rate=rate,
                       ranges=ranges, weights=weights, profile_index=profile, parent_profile=slots,
                       frequency_weight=retention)
