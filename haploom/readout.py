"""From private diploids to two public counts, with one mixture per individual."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from .artefacts import Artefacts, inject, misread, scaled_error
from .libraries import ReadModel, libraries, shared
from .long_reads import bias_bounds, bias_prefix, long_reads, present_alt_fraction
from .molecules import _depth
from .paired_reads import paired_reads

# One experiment has a shared site process and one per-person set of
# genome-wide effects. Within a person, technologies have their own physical
# spans, per-base calls, mapping, foreign-read and chimera laws.
_TECHNOLOGY = {
    "read_length_bp", "fragment_mean_bp", "fragment_sd_bp", "error_rate", "uncalled_base_probability",
    "long_read_mean_bp", "long_read_length_sigma", "read_quality_mean", "read_quality_sd", "substitution_share",
    "reference_bias", "reference_bias_window_bp", "reference_bias_power", "reference_pull", "foreign_read_share",
    "chimera_share", "chimera_min_segment_bp", "chimera_mismap_share", "context_convert", "context_factor",
}


def _independent(depth, target, model, error, dispersion, rng, *, own, alleles, present, row, donor, share):
    """Split the Poisson process before the allelic draws, once per emitter."""
    counts = np.zeros((len(own), 2), np.int64)
    for source, fraction in ((row, 1 - share), (donor, share)):
        if not fraction:
            continue
        pair = own if source == row else alleles[source]
        mean = depth * fraction * target
        if present is None:
            dosage = pair[:, 0] + pair[:, 1]
        else:
            # Each present copy contributes half an intact template's rate.
            mask = present[source]
            copies = mask[:, 0].astype(np.int8) + mask[:, 1]
            mean *= .5 * copies
            dosage = (pair[:, 0] * mask[:, 0] + pair[:, 1] * mask[:, 1]) * np.where(copies == 1, 2, 1)
        total = rng.poisson(mean)
        p = model.heterozygote_alt_probability
        # Count errors at a homozygous ALT marker, retaining very small e.
        probability = np.where(dosage == 1, p, error)
        if dispersion:
            cells = (dosage == 1) & (total > 0)
            concentration = (1 - dispersion) / dispersion
            probability[cells] = rng.beta(p * concentration, (1 - p) * concentration, cells.sum())
        draws = rng.binomial(total, probability)
        alt = np.where(dosage == 2, total - draws, draws)
        counts[:, 0] += total - alt
        counts[:, 1] += alt
    return counts


def _profiles(plan, model):
    """Store the resolved recipe once per distinct technology declaration."""
    people = plan.options.get("sample_libraries", {})
    cohort = plan.options.get("cohort_libraries", {})
    if not isinstance(people, dict) or people.keys() - set(plan.observed):
        raise ValueError("sample_libraries must name observed private IDs")
    if not isinstance(cohort, dict):
        raise ValueError("cohort_libraries must map cohort numbers to lists of libraries")
    cohort = {str(key): value for key, value in cohort.items()}
    if cohort.keys() - set(map(str, plan.cohort)):
        raise ValueError("unknown cohort in cohort_libraries")

    models, ids = [model], {}

    def resolve(entries):
        if not isinstance(entries, (tuple, list)) or not entries:
            raise ValueError("supply a nonempty list of library definitions")
        recipe = []
        for entry in entries:
            if not isinstance(entry, dict) or "depth" not in entry:
                raise ValueError("each library needs an absolute depth contribution")
            options = entry.copy()
            depth = _depth(options.pop("depth"))
            if options.keys() - _TECHNOLOGY:
                raise ValueError(f"unknown technology settings {sorted(options.keys() - _TECHNOLOGY)}")
            key = tuple(sorted(options.items()))
            if key not in ids:
                # A paired source's PCR susceptibility does not act on long reads.
                if not options.get("read_length_bp", model.read_length_bp):
                    options["duplicate_rate"] = 0.
                ids[key] = len(models)
                # The family-wide donor lists have already been resolved.
                # Duplicating them for every technology can be quadratic.
                models.append(replace(model, contamination_samples=(), contamination_donors=(),
                                      contamination_shares=(), **options))
            recipe.append((depth, ids[key]))
        return tuple(recipe)

    default = ((plan.depth, 0),)
    group = {k: resolve(v) for k, v in cohort.items()}
    recipes = tuple(resolve(people[s]) if s in people else group.get(str(plan.cohort[i]), default)
                    for s, i in zip(plan.observed, plan.observed_rows, strict=True))
    return tuple(models), recipes


class ReadDesign:
    """Genome-wide sample factors, donor assignment, technologies and call-set model."""

    def __init__(self, plan, reads, artefacts):
        self.model = model = ReadModel(**reads)
        self.models, self.recipes = _profiles(plan, model)
        # A radius depends only on the marker axis. Retain a table
        # only for windows that another active library will reuse.
        radii = Counter(self.models[j].reference_bias_window_bp
                        for recipe in self.recipes for depth, j in recipe
                        if depth and self.models[j].long_read_mean_bp and self.models[j].reference_bias)
        self.shared_radii = tuple(r for r, count in radii.items() if count > 1)
        self.calls = Artefacts(**artefacts)
        if self.calls.balance_dispersion and any(x.read_length_bp or x.long_read_mean_bp for x in self.models):
            raise ValueError("set balance_dispersion to zero for physical libraries")
        selected = set(plan.observed)
        self.extra = tuple(dict.fromkeys(d for d in model.contamination_donors if d not in selected))
        if set(self.extra) - plan.index.keys():
            raise ValueError("a contamination donor is not in the generated pedigree")
        self.rows = np.array([plan.index[s] for s in (*plan.observed, *self.extra)], dtype=np.intp)
        self.factors = libraries(model, plan.observed, self.extra, plan.rng)


@dataclass
class ReadTruth:
    """Optional differences between the physical chromosomes and the final call set."""

    injected: np.ndarray | None
    replaced: np.ndarray | None
    systematic: np.ndarray | None
    missed: np.ndarray | None


class Sequencing:
    """Shared immutable inputs for independently scheduled sample rows."""

    def __init__(self, plan, panel, data):
        design = plan.reads
        model = design.model
        self.plan, self.bp, self.data = plan, panel.positions, data
        self.contig = panel.axis.contig
        self.n = n = len(plan.samples)
        injected, mask = inject(data.alleles[:n], model.injected_outlier_rate, model.injected_outlier_pattern,
                                plan.observed, self.contig, plan.rng)
        self.alleles = data.alleles
        if mask is not None:
            self.alleles = injected if len(data.alleles) == n else np.concatenate((injected, data.alleles[n:]))
        self.calls = design.calls.prepare(self.contig, self.bp, plan.rng)
        misses = np.empty((n, len(self.bp)), bool) if design.calls.enabled else None
        self.truth = ReadTruth(injected if mask is not None else None, mask, self.calls.systematic, misses)
        # All technologies share the site and regional process. Draw long-read
        # context even when only a subset of this family has long molecules.
        long = next((m for m in design.models if m.long_read_mean_bp), model)
        self.shared = shared(long, self.bp, self.contig, plan.rng)
        self.bounds = {r: bias_bounds(self.bp, r) for r in design.shared_radii}
        self.prefix = None
        if any(m.foreign_read_share and m.long_read_mean_bp and m.reference_bias for m in design.models):
            self.prefix = bias_prefix(self.alleles, data.present)

        self.donor_fractions = None
        if data.present is not None and any(m.chimera_share and m.chimera_mismap_share for m in design.models):
            self.donor_fractions = present_alt_fraction(self.alleles, data.present)

        self.extra = None
        if len(self.bp) and (data.copies is not None or panel.collapsed is not None or model.exogenous_read_share):
            from .extra_reads import bleed_totals, prepare

            totals = None
            if any(m.foreign_read_share for m in design.models):
                totals = bleed_totals(n, data.copies, data.collapsed)
            ancestral = panel.reference_derived.astype(np.int8)
            axes = {}
            self.extra = [prepare(self.bp, m, n, data.copies, panel.collapsed, data.collapsed, panel.psv,
                                  self.shared.exogenous, ancestral=ancestral, totals=totals, axes=axes)
                          for m in design.models]

    def row(self, i, destination):
        """Generate a single observed row. Write misses only after every library."""
        plan, bp = self.plan, self.bp
        sample = plan.observed[i]
        design, present = plan.reads, self.data.present
        state, model = design.factors, design.model
        if not len(bp):
            return
        pair = self.alleles[i]
        mask = self.truth.replaced
        own = pair
        if model.allele_misread:
            own = misread(pair, None if mask is None else mask[i], model.allele_misread,
                          plan.rng("misread", self.contig, sample))
        donor, share = int(state.donor[i]), float(state.share[i])
        factor = float(state.error_factor[i])
        common = dict(own=own, alleles=self.alleles, present=present, row=i, donor=donor, share=share)
        regional = self.shared.regional(sample) if model.region_depth_cv else self.shared.site
        target = envelope = regional
        if model.count_dispersion or model.dropout_fraction:
            generator = plan.rng("dispersion", self.contig, sample) if model.count_dispersion else None
            target, envelope = self.shared.target(sample, generator, with_envelope=True, regional=regional)
        destination.fill(0)
        for component, (nominal, j) in enumerate(design.recipes[i]):
            if not nominal:
                continue
            settings = design.models[j]
            depth = nominal * float(state.depth_factor[i])
            error = (float(scaled_error(settings.error_rate, factor)) if model.library_error_sigma
                     else settings.error_rate)
            duplicate = float(state.duplicate[i]) if settings.read_length_bp else 0.
            rng = plan.rng("reads", self.contig, sample, component)
            if settings.read_length_bp:
                counts = paired_reads(bp, depth, target, settings, rng, n=self.n, duplicate=duplicate,
                                      error_rate=error, **common)
            elif settings.long_read_mean_bp:
                counts = long_reads(bp, depth, target, settings, rng, n=self.n,
                                    context_allele=self.shared.context_allele,
                                    context_strength=self.shared.context_strength,
                                    bias_prefix=self.prefix, envelope_target=envelope,
                                    bounds=self.bounds.get(settings.reference_bias_window_bp),
                                    donor_fractions=self.donor_fractions, **common)
            else:
                counts = _independent(depth, target, settings, error, design.calls.balance_dispersion, rng, **common)

            if self.extra is not None:
                self.extra[j].add(counts, row=i, depth=depth, regional=regional, target=target,
                                  donor=donor, share=share, duplicate=duplicate, error_rate=error,
                                  exogenous=float(state.exogenous[i]),
                                  rng=plan.rng("extra", self.contig, sample, component))
            if settings.uncalled_base_probability:
                counts -= rng.binomial(counts, settings.uncalled_base_probability)
            # Keep the combined depth in range before any caller can merge REF and ALT.
            if np.any(counts < 0) or np.any(counts > np.iinfo(np.int64).max - destination):
                raise ValueError("allele depth outside signed int64 range")
            destination += counts
        if np.any(destination[:, 1] > np.iinfo(np.int64).max - destination[:, 0]):
            raise ValueError("combined depth outside signed int64 range")
        if self.truth.missed is not None:
            self.truth.missed[i] = self.calls.apply(destination, pair, None if present is None else present[i],
                                                    sample, factor, plan.rng)
