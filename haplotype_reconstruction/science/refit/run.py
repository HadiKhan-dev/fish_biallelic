"""Refit the painted founder panels without changing their released painting."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ...contracts.likelihoods import gather_likelihoods
from ...contracts.refit import ComponentRefit, FounderRefit, RefitMoveSource, SiteMiss
from ...contracts.roles import record_field
from ...core.errors import InvariantError
from ..shared.cohort import gather_laws, painting_cohort
from ..shared.observation import apply_site_overrides, background_likelihoods, miss_likelihoods, mix_likelihoods
from ..shared.parameters import RELEASE_LOG_ODDS
from .parameters import CARRIER_CLASS_EDGES, RefitParameters
from .refit import AcceptancePriors, class_priors, refit_alleles, start_gain_histogram, withhold_unidentified
from .weights import carrier_labels, carrier_masses
from .yield_loss import contig_depth_profile, estimate_component_yields, refit_yield_loss

if TYPE_CHECKING:
    from ...contracts.evidence import ContigEvidence
    from ...contracts.painting import Painting


def _components(painting: Painting, evidence: ContigEvidence, config: RefitParameters, site_miss: SiteMiss | None = None,
                emission_cohort=None):
    """(units, inputs): the painted components with their panels and sites, and the per-component reader of carrier
    labels, mixed likelihoods, observed cells and carrier masses (the painting's outlier rate; with ``site_miss`` the
    observation law's allele-loss channel at the run's site rates, science.refit.miss; ``emission_cohort`` the redraw
    law of the painting's emissions, None: the evidence's cohort law)."""
    if emission_cohort is None:
        emission_cohort = evidence.loo_frequencies
    founder = evidence.founder_view()
    units = []
    for component in painting.components:
        panel = component.panel
        if panel is None:
            raise InvariantError("refit requires the painted component panel")
        units.append((component, panel, panel.site_indices()))

    cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
    rates = None if site_miss is None else site_miss.dense(evidence.n_sites)
    if site_miss is not None and site_miss.has_classes and not site_miss.has_overrides:
        raise InvariantError("site_miss carries gated class sites whose override likelihoods were not materialized")
    override_sites = site_miss.override_sites if site_miss is not None and site_miss.has_overrides else None
    override_gl = site_miss.override_gl if override_sites is not None else None
    has_nan_override = False if override_gl is None else bool(np.isnan(override_gl).any())

    def inputs(component, panel, sites):
        """(carrier labels, mixed likelihoods, observed, carrier masses) of one component. The carriers are the decoded
        pair path wherever both tracks name a singleton anchored class (science.refit.weights.carrier_labels, no
        release gate); each carrier cell is the mixture w P' + (1 - w) B of its pair's mass w (FR08,
        science.refit.weights.carrier_masses: on the genotype-likelihood route the fixed-model GL division with a
        top-four remainder approximation, on the read-state route the full-data read-state mass), and the masses of
        each track's row are what the refit's counts read.

        The cell is scored under the refit's observation law: gated conversion/misfit class overrides and the
        allele-loss channel at the site rates (FR09: L_m before the misread and the redraw, so P' and B are both on
        the updated law; ordinary sites keep raw L unchanged). The weight w is the painting's label posterior with the
        focal site removed: the division removes the factor the painting itself multiplied in, which the first painting
        computed on raw L, so w reads the raw likelihoods. It does not depend on the focal site's observation law (the
        site is held out)."""
        labels = carrier_labels(component, panel.positions)
        raw = gather_likelihoods(founder.likelihoods, sites)
        gl = (
            raw
            if override_sites is None
            else apply_site_overrides(
                raw, sites, evidence.likelihoods.shape[1], override_sites, override_gl, has_nan=has_nan_override,
            )
        )
        if rates is not None:
            gl = miss_likelihoods(gl, rates[sites], site_miss.homozygote_factor)
        background = background_likelihoods(gl, gather_laws(cohort, sites))
        likelihoods = mix_likelihoods(gl, background, painting.robustness_epsilon, painting.allele_misread)
        masses = carrier_masses(painting, component, panel, raw, evidence.observed[:, sites], sites, emission_cohort)
        # one [N, L] temporary: (1 - w) B in place
        w = masses[:, :, 0]
        wb = np.subtract(1.0, w)
        wb *= background
        likelihoods *= w[:, :, None]
        likelihoods += wb[:, :, None]
        del wb, gl, raw, background
        return labels, likelihoods, np.ascontiguousarray(founder.observed[:, sites]), masses

    return units, inputs


def chromosome_histogram(painting: Painting, evidence: ContigEvidence, config: RefitParameters,
                         site_miss: SiteMiss | None = None, emission_cohort=None) -> np.ndarray:
    """Pass 1 (ADVICE2 12.2): the contig's start-state single-flip gain histogram by carrier class, int64 counts (a sum
    over contigs is exact in any order). The run's class priors pool every analysed contig's histogram (N0run, the arm
    frozen by gate G7', ADVICE2 16.2: one coefficient per class and run). The gains and classes are the refit's own:
    the posterior carriers with each cell mixed by its pair mass and the classes of the expected carrier counts
    (4.36). ``site_miss``: the run's site allele-loss rates (the refit's observation law); ``emission_cohort``: the
    redraw law of the painting's emissions (the carrier masses; None: the evidence's cohort law)."""
    units, inputs = _components(painting, evidence, config, site_miss, emission_cohort)
    histogram = None
    for component, panel, sites in units:
        labels, likelihoods, observed, masses = inputs(component, panel, sites)
        part = start_gain_histogram(
            panel.released, labels[:, 0], labels[:, 1], likelihoods, observed, np.arange(len(sites), dtype=np.int64),
            mass_first=masses[:, :, 1], mass_second=masses[:, :, 2],
        )
        histogram = part if histogram is None else histogram + part
        del labels, likelihoods, observed, masses
    return histogram if histogram is not None else np.zeros((len(CARRIER_CLASS_EDGES) + 1, 1), dtype=np.int64)


def run_priors(histograms) -> AcceptancePriors:
    """The run's class priors from the analysed contigs' histograms (summed; pooled run-wide by the 4,096-cell rule)."""
    histograms = [np.asarray(h) for h in histograms]
    if not histograms:
        return class_priors(np.zeros((len(CARRIER_CLASS_EDGES) + 1, 1), dtype=np.int64))
    width = max(h.shape[1] for h in histograms)
    total = np.zeros((histograms[0].shape[0], width), dtype=np.int64)
    for h in histograms:
        total[:, : h.shape[1]] += h.astype(np.int64)
    return class_priors(total)


def refit_chromosome(
    painting: Painting, evidence: ContigEvidence, config: RefitParameters, *, reverse: bool = False,
    priors: AcceptancePriors | None = None, emission_cohort=None, site_miss: SiteMiss | None = None,
    read_model=None, corrected_rows: tuple[int, ...] = (),
) -> FounderRefit:
    """Refit every painted component of one chromosome; the painting is unchanged.

    ``painting`` must carry its panels (painting.records.load(..., assembly=assembly));
    ``evidence`` is the contig's evidence (its founder view is used here). ``priors``: the run's class priors
    (run_priors over every analysed contig); without them the contig's own histogram (a one-contig run).
    ``emission_cohort``: the redraw law of the painting's own emissions (the calibration's reference law; None: the
    evidence's cohort law, as a painting without calibration reads). The carriers are the decoded pair path with no
    release gate; every carrier cell is weighted by the held-out probability of its class pair (FR08,
    science.refit.weights; the full-data mass on the read-state route) and every count (carrier classes, supporters)
    counts each carrier by its mass of the row (4.36); the class priors' histogram (chromosome_histogram) scores the
    same cells. ``site_miss``: the run's site allele-loss rates on this contig (FR09, science.refit.miss; None: m = 0
    everywhere). When ``evidence.counts`` and ``read_model`` are both supplied, also runs the per-founder Quasi-Poisson
    read-yield channel and loss-only refit (FR10, science.refit.yield_loss), excluding both ``evidence.founder_excluded``
    and QC-A ``corrected_rows`` and strictly skipping Front-1A gated ``site_miss`` loss/conversion/misfit sites.
    """
    if emission_cohort is None:
        emission_cohort = evidence.loo_frequencies
    units, inputs = _components(painting, evidence, config, site_miss, emission_cohort)
    if priors is None:
        priors = run_priors([chromosome_histogram(painting, evidence, config, site_miss, emission_cohort)])

    use_yield = evidence.counts is not None and read_model is not None
    if use_yield:
        counts_all = np.asarray(
            evidence.counts if isinstance(evidence.counts, np.ndarray) else evidence.counts.materialise(),
            dtype=np.int32,
        )
        positions_all = np.asarray(evidence.positions, dtype=np.int64)
        yield_excluded = np.asarray(evidence.founder_excluded, dtype=np.bool_).copy()
        if corrected_rows:
            yield_excluded[np.asarray(corrected_rows, dtype=np.int64)] = True
        mu, site_dp, denom = contig_depth_profile(counts_all, yield_excluded)
        err_s, het_s = read_model.error_and_heterozygote()
        inv_conc = float(read_model.heterozygote_inverse_concentration)
        yield_cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
        skip_parts = []
        if site_miss is not None:
            if len(site_miss.sites):
                skip_parts.append(np.asarray(site_miss.sites, dtype=np.int64))
            if site_miss.has_classes and site_miss.class_sites is not None:
                skip_parts.append(np.asarray(site_miss.class_sites, dtype=np.int64))
            if site_miss.has_overrides and site_miss.override_sites is not None:
                skip_parts.append(np.asarray(site_miss.override_sites, dtype=np.int64))
        skip_ev_sites = np.unique(np.concatenate(skip_parts)) if skip_parts else np.zeros(0, dtype=np.int64)

    classes = len(priors.cells)
    changed_by_class = np.zeros(classes, dtype=np.int64)
    filled_by_class = np.zeros(classes, dtype=np.int64)
    guard_sites = 0
    certificate = np.zeros(3, dtype=np.int64)
    components = []
    for component, panel, sites in units:
        labels, likelihoods, observed, masses = inputs(component, panel, sites)
        refit_calls, gain, guard, cell_class, residual = refit_alleles(
            panel.released,
            labels[:, 0],
            labels[:, 1],
            likelihoods,
            observed,
            np.arange(len(sites), dtype=np.int64),
            thresholds=priors.threshold,
            release_log_odds=RELEASE_LOG_ODDS,
            # A flat fill prior (ADVICE2 section 16): with the cohort allele frequency as the prior, wrong fills
            # exceeded the flat arm's on the development replays, so a fill weighs the carriers' evidence alone.
            cohort_alt=np.full(len(sites), 0.5),
            coordinate_sweeps=config.coordinate_sweeps,
            min_supporters=config.min_supporters,
            reverse=reverse,
            mass_first=masses[:, :, 1],
            mass_second=masses[:, :, 2],
            pair_mass=masses[:, :, 0],
        )
        inference = np.where(panel.inference >= 0, refit_calls, -1).astype(np.int8)
        # Published calls: a called cell the refit scores but cannot identify (one scoring carrier) is released
        # unknown; the inference keeps it (withhold_unidentified). The changed cells and class counts above are the
        # refit's moves.
        published = withhold_unidentified(refit_calls, cell_class, priors.threshold)
        primary_moved = refit_calls != panel.released
        yield_moved = np.zeros(refit_calls.shape, dtype=np.bool_)

        yield_sites: np.ndarray | None = None
        yield_rho: np.ndarray | None = None
        if use_yield:
            y_est = estimate_component_yields(
                counts_all,
                sites,
                positions_all[sites],
                component.labels[:, 0, :],
                component.labels[:, 1, :],
                component.bins.edges,
                yield_excluded,
                panel.released.shape[0],
                mu,
                site_dp,
                denom,
            )
            active_cols = y_est.active_sites
            active_rho = y_est.rho_loss
            if len(active_cols) and len(skip_ev_sites):
                keep_yield = ~np.isin(sites[active_cols], skip_ev_sites)
                active_cols = active_cols[keep_yield]
                active_rho = np.ascontiguousarray(active_rho[:, keep_yield], dtype=np.float64)
            if len(active_cols):
                yield_sites = active_cols
                yield_rho = active_rho
                published_before = published
                published, inference = refit_yield_loss(
                    published,
                    inference,
                    panel.inference,
                    labels,
                    masses[:, :, 0],
                    observed,
                    counts_all,
                    sites,
                    yield_cohort,
                    yield_sites,
                    yield_rho,
                    err_s,
                    het_s,
                    inv_conc,
                    float(painting.robustness_epsilon),
                    float(painting.allele_misread),
                    int(config.min_supporters),
                    mass_first=masses[:, :, 1],
                    mass_second=masses[:, :, 2],
                    excluded_rows=corrected_rows,
                    skip_ev_sites=skip_ev_sites,
                )
                yield_moved = published != published_before
                if np.any(yield_moved):
                    refit_calls = np.array(refit_calls, dtype=np.int8, copy=True)
                    refit_calls[yield_moved] = published[yield_moved]

        del labels, likelihoods, observed, masses
        rows, columns = np.nonzero(refit_calls != panel.released)
        pm_at = primary_moved[rows, columns]
        ym_at = yield_moved[rows, columns]
        move_source = np.where(
            ym_at,
            np.where(pm_at, int(RefitMoveSource.PRIMARY_OVERRIDDEN_BY_YIELD), int(RefitMoveSource.YIELD_ONLY)),
            int(RefitMoveSource.PRIMARY),
        ).astype(np.uint8)
        move_gain = np.where(ym_at, np.nan, gain[rows, columns]).astype(np.float64)
        yield_reversed = int(np.count_nonzero(primary_moved & yield_moved & (refit_calls == panel.released)))
        filled = panel.released[rows, columns] < 0
        released = refit_calls[rows, columns] >= 0
        index = cell_class[rows, columns].astype(np.int64)
        valid = index >= 0
        np.add.at(changed_by_class, index[valid & ~filled & released], 1)
        np.add.at(filled_by_class, index[valid & filled], 1)
        guard_sites += int(np.count_nonzero(guard))
        certificate += residual.sum(axis=1)
        components.append(
            ComponentRefit(
                released=published,
                inference=inference,
                panel=replace(panel, released=published, inference=inference),
                changed_rows=rows.astype(np.int64),
                changed_sites=columns.astype(np.int64),
                gain_nats=move_gain,
                filled=filled,
                yield_sites=yield_sites,
                yield_rho=yield_rho,
                move_source=move_source,
                yield_reversed_alleles=yield_reversed,
            )
        )
    excluded = tuple(
        sample for sample, flag in zip(evidence.sample_ids, evidence.founder_excluded, strict=True) if flag
    )
    return FounderRefit(
        contig=painting.contig,
        sample_ids=tuple(painting.sample_ids),
        components=tuple(components),
        excluded_samples=excluded,
        class_cells=np.asarray(priors.cells, dtype=np.int64),
        class_positive=np.asarray(priors.positive, dtype=np.int64),
        class_discordance=np.asarray(priors.coefficient, dtype=np.float64),
        class_penalty=np.asarray(priors.penalty, dtype=np.float64),
        class_bound=np.asarray(priors.bound, dtype=bool),
        class_changed=changed_by_class,
        class_filled=filled_by_class,
        guard_sites=guard_sites,
        eligible_remaining=int(certificate[0]),
        refused_by_support=int(certificate[1]),
        eligible_after_fills=int(certificate[2]),
    )


@dataclass(frozen=True)
class RefitSummary:
    """Exact per-contig counts and median accepted/ambiguous-cell primary-refit gain."""

    contig: str = record_field("report", dtype="str", units="1")
    components: int = record_field("report", dtype="int64", units="1")
    founder_rows: int = record_field("report", dtype="int64", units="1")
    sites: int = record_field("report", dtype="int64", units="1")
    called_alleles: int = record_field("report", dtype="int64", units="1")
    changed_alleles: int = record_field("report", dtype="int64", units="1")
    ambiguous_alleles: int = record_field("report", dtype="int64", units="1")
    filled_alleles: int = record_field("report", dtype="int64", units="1")
    changed_inference_alleles: int = record_field("report", dtype="int64", units="1")
    changed_sites: int = record_field("report", dtype="int64", units="1")
    median_changed_gain_nats: float | None = record_field("report", dtype="float64", units="nats")
    excluded_samples: tuple[str, ...] = record_field("report", dtype="tuple[str]", units="1")
    guard_sites: int = record_field("report", dtype="int64", units="1", default=0)
    yield_changed_alleles: int = record_field("report", dtype="int64", units="1", default=0)
    yield_reversed_alleles: int = record_field("report", dtype="int64", units="1", default=0)


def summary(refit: FounderRefit) -> RefitSummary:
    """Small per-chromosome summary (log line, stage summary table)."""
    primary_parts = []
    yield_changed = 0
    yield_reversed = 0
    total_changed = 0
    for component in refit.components:
        total_changed += len(component.changed_rows)
        yield_reversed += int(component.yield_reversed_alleles)
        if component.move_source is not None:
            primary_mask = (component.move_source == int(RefitMoveSource.PRIMARY)) & np.isfinite(component.gain_nats)
            if np.any(primary_mask):
                primary_parts.append(component.gain_nats[primary_mask])
            yield_changed += int(np.count_nonzero(component.move_source != int(RefitMoveSource.PRIMARY)))
        else:
            finite_mask = np.isfinite(component.gain_nats)
            if np.any(finite_mask):
                primary_parts.append(component.gain_nats[finite_mask])
    primary_gains = np.concatenate(primary_parts) if primary_parts else np.zeros(0, dtype=np.float64)
    return RefitSummary(
        contig=refit.contig,
        components=len(refit.components),
        founder_rows=sum(c.released.shape[0] for c in refit.components),
        sites=sum(c.released.shape[1] for c in refit.components),
        called_alleles=sum(int(np.sum(c.released >= 0)) for c in refit.components),
        changed_alleles=total_changed,
        ambiguous_alleles=sum(int(np.sum(c.released[c.changed_rows, c.changed_sites] < 0)) for c in refit.components),
        filled_alleles=sum(int(np.sum(c.filled)) for c in refit.components),
        changed_inference_alleles=sum(
            int(np.sum(c.inference[c.changed_rows, c.changed_sites] >= 0)) for c in refit.components
        ),
        changed_sites=sum(len(np.unique(c.changed_sites)) for c in refit.components),
        median_changed_gain_nats=float(np.median(primary_gains)) if len(primary_gains) else None,
        excluded_samples=tuple(refit.excluded_samples),
        guard_sites=int(refit.guard_sites),
        yield_changed_alleles=yield_changed,
        yield_reversed_alleles=yield_reversed,
    )
