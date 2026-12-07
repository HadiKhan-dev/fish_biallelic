"""Refit the painted founder panels without changing their released painting."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ...contracts.likelihoods import gather_likelihoods
from ...contracts.refit import ComponentRefit, FounderRefit, SiteMiss
from ...contracts.roles import record_field
from ...core.errors import InvariantError
from ..shared.cohort import gather_laws, painting_cohort
from ..shared.observation import background_likelihoods, miss_likelihoods, mix_likelihoods
from ..shared.parameters import RELEASE_LOG_ODDS
from .parameters import CARRIER_CLASS_EDGES, RefitParameters
from .refit import AcceptancePriors, class_priors, refit_alleles, start_gain_histogram, withhold_unidentified
from .weights import carrier_labels, carrier_masses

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

    def inputs(component, panel, sites):
        """(carrier labels, mixed likelihoods, observed, carrier masses) of one component. The carriers are the decoded
        pair path wherever both tracks name a singleton anchored class (science.refit.weights.carrier_labels, no
        release gate); each carrier cell is the mixture w P' + (1 - w) B of its pair's mass w (FR08,
        science.refit.weights.carrier_masses: on the genotype-likelihood route the fixed-model GL division with a
        top-four remainder approximation, on the read-state route the full-data read-state mass), and the masses of
        each track's row are what the refit's counts read.

        The cell is scored under the refit's observation law: the allele-loss channel at the site rates (FR09: L_m before
        the misread and the redraw, so P' and B are both on L_m; m = 0 leaves L unchanged). The weight w is the
        painting's label posterior with the focal site removed: the division removes the factor the painting itself
        multiplied in, which the first painting computed at m = 0, so w reads the raw likelihoods. It does not depend
        on the focal site's observation law (the site is held out)."""
        labels = carrier_labels(component, panel.positions)
        raw = gather_likelihoods(founder.likelihoods, sites)
        gl = raw if rates is None else miss_likelihoods(raw, rates[sites], site_miss.homozygote_factor)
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
    everywhere).
    """
    if emission_cohort is None:
        emission_cohort = evidence.loo_frequencies
    units, inputs = _components(painting, evidence, config, site_miss, emission_cohort)
    if priors is None:
        priors = run_priors([chromosome_histogram(painting, evidence, config, site_miss, emission_cohort)])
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
        del labels, likelihoods, observed, masses
        rows, columns = np.nonzero(refit_calls != panel.released)
        filled = panel.released[rows, columns] < 0
        released = refit_calls[rows, columns] >= 0
        index = cell_class[rows, columns].astype(np.int64)
        valid = index >= 0
        np.add.at(changed_by_class, index[valid & ~filled & released], 1)
        np.add.at(filled_by_class, index[valid & filled], 1)
        guard_sites += int(np.count_nonzero(guard))
        certificate += residual.sum(axis=1)
        inference = np.where(panel.inference >= 0, refit_calls, -1).astype(np.int8)
        # Published calls: a called cell the refit scores but cannot identify (one scoring carrier) is released
        # unknown; the inference keeps it (withhold_unidentified). The changed cells and class counts above are the
        # refit's moves.
        published = withhold_unidentified(refit_calls, cell_class, priors.threshold)
        components.append(
            ComponentRefit(
                released=published,
                inference=inference,
                panel=replace(panel, released=published, inference=inference),
                changed_rows=rows.astype(np.int64),
                changed_sites=columns.astype(np.int64),
                gain_nats=gain[rows, columns],
                filled=filled,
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
    """Exact per-contig counts and median accepted/ambiguous-cell gain."""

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


def summary(refit: FounderRefit) -> RefitSummary:
    """Small per-chromosome summary (log line, stage summary table)."""
    gains = np.concatenate([component.gain_nats for component in refit.components]) if refit.components else np.zeros(0)
    return RefitSummary(
        contig=refit.contig,
        components=len(refit.components),
        founder_rows=sum(c.released.shape[0] for c in refit.components),
        sites=sum(c.released.shape[1] for c in refit.components),
        called_alleles=sum(int(np.sum(c.released >= 0)) for c in refit.components),
        changed_alleles=len(gains),
        ambiguous_alleles=sum(int(np.sum(c.released[c.changed_rows, c.changed_sites] < 0)) for c in refit.components),
        filled_alleles=sum(int(np.sum(c.filled)) for c in refit.components),
        changed_inference_alleles=sum(
            int(np.sum(c.inference[c.changed_rows, c.changed_sites] >= 0)) for c in refit.components
        ),
        changed_sites=sum(len(np.unique(c.changed_sites)) for c in refit.components),
        median_changed_gain_nats=float(np.median(gains)) if len(gains) else None,
        excluded_samples=tuple(refit.excluded_samples),
        guard_sites=int(refit.guard_sites),
    )
