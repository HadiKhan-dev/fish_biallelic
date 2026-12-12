"""Painting + raw evidence -> transmission-scoring inputs of one chromosome (PreparedChromosome).

Per painted component: every sample's source laws as a candidate parent (science.pedigree.read_sources: the
painting's emissions at its path strength with its read state, and its own normalised transition table), at most
``markers_per_bin`` evenly spaced selected markers per painting bin with their genotype likelihoods, the painted state
classes (junction counts), and the meiotic switch probability and the measured map length between bins.

Method: docs/methods/pedigree.md#preparation-markers-and-source-factors
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numba
import numpy as np
from numba import prange

from haplotype_reconstruction.science.painting.parameters import (
    NOMINAL_WINDOW_SITES,
    READ_STATE_BATCH_BYTES,
    PaintingParameters,
)

from ...contracts.evidence import ContigEvidence
from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.likelihoods import gather_likelihoods, likelihood_window_sites
from ...contracts.painting import ComponentPainting, Painting, TrackStatus
from ...contracts.pedigree import ChildReads, HammingTransition, PreparedChromosome, PreparedComponent, SourceLaws
from ...core.errors import InputError
from ...core.kernels import kernel
from ..painting import api as painting_hmm
from ..shared.cohort import gather_laws, painting_cohort
from ..shared.observation import background_likelihoods, miss_rates, mix_likelihoods
from ..shared.recombination import haldane_fraction
from . import child_reads, junctions, projection, read_sources
from .kernels.preparation import OVERLOADS
from .read_gaps import foreign_reads
from .numerical_parameters import INFORMATIVE_GL_SPREAD, SELECTOR_SWITCH_FLOOR
from .scoring_parameters import PreparationParameters
from .workspace_parameters import EMISSION_SAMPLE_BLOCK

# Painting tracks whose class is not an anchored founder identity (painting TrackStatus values).
_BACKGROUND_STATUS = TrackStatus.BACKGROUND
_UNANCHORED_STATUS = TrackStatus.UNANCHORED_TRAJECTORY
# Samples per block of a recomputed emission array: each block boundary lets this chromosome
# worker's CPU lease grow (no value changes).
_EMISSION_SAMPLE_BLOCK = EMISSION_SAMPLE_BLOCK
OMITTED = "no_observed_nonuniform_component_evidence"
# Smallest selector switch probability between bins (bins at equal map positions keep a finite switch cost).


def selected_markers(
    positions: np.ndarray, bin_edges: np.ndarray, markers_per_bin: int
) -> tuple[np.ndarray, np.ndarray]:
    """(indices into ``positions`` of the selected markers, bin-major; markers per bin [B]).

    A bin with more than ``markers_per_bin`` painting sites keeps the evenly spaced sites
    first + floor(slot * count / markers_per_bin).
    """
    n_bins = len(bin_edges) - 1
    chosen = []
    counts = np.zeros(n_bins, dtype=np.int64)
    for block in range(n_bins):
        first = int(np.searchsorted(positions, bin_edges[block]))
        last = int(np.searchsorted(positions, bin_edges[block + 1]))
        count = last - first
        if count < 1:
            continue
        if count <= markers_per_bin:
            indices = np.arange(first, last, dtype=np.int64)
        else:
            step = count / float(markers_per_bin)
            indices = np.asarray([first + int(slot * step) for slot in range(markers_per_bin)], dtype=np.int64)
        counts[block] = len(indices)
        chosen.append(indices)
    return (np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)), counts


@kernel(overloads=OVERLOADS["prepare._informative_counts"], cache=True, parallel=True, nogil=True)
def _informative_counts(likelihoods, observed, sites, spread):
    """int64 [N]: observed sites among ``sites`` whose GL row spread exceeds ``spread``."""
    counts = np.zeros(likelihoods.shape[0], dtype=np.int64)
    for sample in prange(likelihoods.shape[0]):
        count = 0
        for site in sites:
            a, b, c = likelihoods[sample, site, 0], likelihoods[sample, site, 1], likelihoods[sample, site, 2]
            if observed[sample, site] and max(a, b, c) - min(a, b, c) > spread:
                count += 1
        counts[sample] = count
    return counts


def _evidence_sites(evidence_positions: np.ndarray, positions: np.ndarray, *, contig: str = "unknown") -> np.ndarray:
    indices = np.searchsorted(evidence_positions, positions)
    present = indices < len(evidence_positions)
    if len(evidence_positions):
        present &= evidence_positions[np.minimum(indices, len(evidence_positions) - 1)] == positions
    if not np.all(present):
        missing = int(positions[np.flatnonzero(~present)[0]])
        raise InputError(f"painted sites are missing from the evidence record; contig={contig}, position={missing}")
    return indices.astype(np.int64)


def path_correlation(painting: Painting) -> float:
    """r of the painting's PATH strength, (path_divisor - 1) / (NOMINAL_WINDOW_SITES - 1), the strength at which the
    pedigree reads the painting's evidence (painting.calibration.correlation). The pedigree asks which painted labels
    a sample shares with a candidate relative, a question about the decoded path; the confidence strength (the
    published site_correlation) weighs the painting's release posteriors and family phase. Read at the confidence
    strength (up to 128 on crosses without sequenced parents), the evidence that tells a full sib from a parent is
    divided away: the release matrix of 4.20 released two full sibs as parent and child."""
    return (float(painting.path_divisor) - 1.0) / (NOMINAL_WINDOW_SITES - 1)


def scalar_emissions(
    likelihoods,
    observed,
    sites: np.ndarray,
    samples: slice,
    alt_probability: np.ndarray,
    background_frequency: np.ndarray,
    bin_starts: np.ndarray,
    bin_stops: np.ndarray,
    config: PaintingParameters,
    *,
    cohort: np.ndarray,
    robustness_epsilon: float,
    allele_misread: float = 0.0,
    site_correlation: float,
    parts=None,
    columns=None,
    window_index: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The source chain's tempered label emissions of one sample batch, an emission builder (painting.emissions.
    EmissionBuilder; ``cohort`` float64 [L, 3] the contig's cohort genotype law, bound by the caller): the painting's
    binned log emissions of the mixed window divided by the reference window's design effect at ``site_correlation``,
    with the observed flags and informative sites. The pedigree stage wraps it in the painting's read-state builder
    (stages.painting.read_state.stage_builder) when the painting carries the read state."""
    if parts is not None or columns is not None:
        raise InputError("the pedigree's source emissions take whole bins of contig columns")
    values, seen = painting_hmm.gather_sites(likelihoods, observed, sites, samples)
    values = painting_hmm.mix_window(values, background_likelihoods(values, gather_laws(cohort, sites, samples)),
                                     robustness_epsilon, allele_misread)
    emissions = painting_hmm.binned_emissions(
        values, seen, alt_probability, background_frequency, bin_starts, bin_stops, log_floor=config.emission_log_floor
    )
    w_idx = (
        np.arange(len(bin_starts), dtype=np.int64)
        if window_index is None
        else np.asarray(window_index, dtype=np.int64)
    )
    emissions /= painting_hmm.design_effect(values, seen, bin_starts, site_correlation, w_idx)[:, None, :]
    return emissions, seen, painting_hmm.informative_sites(values, seen)


def _site_parts(
    read_builder, evidence: ContigEvidence, sites: np.ndarray, samples: slice, informative: np.ndarray, flags,
    painted: ComponentPainting, painting_config: PaintingParameters, robustness_epsilon: float, site_correlation: float,
    allele_misread: float,
) -> read_sources.SiteParts:
    """The batch's per-site read-state parts at the painting's selected sites (the within-bin class posteriors of
    BACKGROUND's transmitted allele): the builder's label-independent parts, the raw genotype likelihoods and observed
    flags, and the bins' tempering weights at the path strength (the read builder's own)."""
    deep, composed, laws, class_lik = read_builder.site_parts(sites, samples)
    gl, seen = painting_hmm.gather_sites(evidence.likelihoods, evidence.observed, sites, samples)
    miss, homozygote_factor = miss_rates(evidence.likelihoods, sites)  # gl is L_m (science.shared.observation)
    states, bins = painted.states, painted.bins
    alt = np.vstack([states.alt_probability(), np.asarray(states.background_frequency)[None, :]])
    return read_sources.SiteParts(
        deep=deep, composed=composed, laws=laws, class_lik=class_lik, gl=gl, seen=seen & flags,
        cohort=background_likelihoods(gl, gather_laws(read_builder.cohort, sites, samples)),
        alt=alt,
        weight=painting_hmm.design_weights(informative, bins.starts, site_correlation, bins.window_index),
        site_start=np.asarray(bins.starts, dtype=np.int64), site_stop=np.asarray(bins.stops, dtype=np.int64),
        epsilon=float(robustness_epsilon),
        allele_misread=allele_misread,
        foreign=foreign_reads(read_builder, sites, samples),
        miss=miss,
        homozygote_factor=homozygote_factor,
    )


def _source_laws(
    painted: ComponentPainting,
    evidence: ContigEvidence,
    sites: np.ndarray,
    markers: read_sources.MarkerInputs,
    painting_config: PaintingParameters,
    robustness_epsilon: float,
    transition: HammingTransition,
    selector: np.ndarray,
    available: np.ndarray,
    claim_threads: Callable[[], None],
    component_index: int,
    cohort,
    site_correlation: float,
    read_builder: Callable | None = None,
    *,
    allele_misread: float = 0.0,
) -> tuple[SourceLaws, ChildReads | None]:
    """Every sample's source laws and, with the read state, its read state as a child (child_reads), one sample
    batch's emissions, read state and GL live at a time.

    Each candidate's chain is independent. Without a read builder (the painting has no read state) the emissions are
    the painting's packed cache when it is at the requested strength, else rebuilt (scalar_emissions); with one, the
    read builder serves the emissions, the read matrices and the per-site parts of the batch, from which the batch's
    child read terms come too (the same parts at the selected markers)."""
    states, bins = painted.states, painted.bins
    samples, n_states, n_bins = evidence.n_samples, states.n_states, bins.n_bins
    features = n_states * (n_states + 1) // 2
    pair_mass = np.empty((samples, n_bins, features), dtype=np.float64)
    pi = np.empty((samples, n_bins, n_states), dtype=np.float64)
    flows = {name: np.empty((samples, max(0, n_bins - 1), n_states), dtype=np.float64)
             for name in ("diagonal_flow", "outgoing_flow", "incoming_flow")}
    background_alt = np.empty((samples, len(markers.site)), dtype=np.float64)
    reads = []
    alt_probability = states.alt_probability()
    step = _EMISSION_SAMPLE_BLOCK
    if read_builder is not None:
        # one batch's working set: the builder's (read matrices, parts and their transient inputs) plus the source
        # recurrence's backward vectors and entering vectors and the per-site parts it copies
        classes = int(painting_config.read_classes)
        width = classes + 1 if read_builder.foreign_read_share else classes
        recurrence = 8 * n_bins * width * (n_states * n_states + n_states) + 8 * len(sites) * (
            classes * classes + 5 * classes + 4)
        per_sample = read_builder.sample_bytes(sites, n_states, n_bins, False) + recurrence
        # at least one sample per thread: the read parts' per-batch passes over the sites (operator composition) and
        # the chain kernels (parallel over samples) amortise over the batch; values do not depend on the batch
        requested = max(_EMISSION_SAMPLE_BLOCK, numba.get_num_threads())
        step = max(1, min(requested, READ_STATE_BATCH_BYTES // per_sample))
    for first in range(0, samples, step):
        last = min(samples, first + step)
        batch = slice(first, last)
        claim_threads()
        read = site_parts = None
        if read_builder is None:
            emissions = scalar_emissions(
                evidence.likelihoods, evidence.observed, sites, batch, alt_probability, states.background_frequency,
                bins.starts, bins.stops, painting_config, cohort=cohort,
                robustness_epsilon=robustness_epsilon, allele_misread=allele_misread, site_correlation=site_correlation,
                window_index=bins.window_index,
            )[0]
        else:
            built, flags, informative = read_builder(
                evidence.likelihoods, evidence.observed, sites, batch, alt_probability, states.background_frequency,
                bins.starts, bins.stops, painting_config, robustness_epsilon=robustness_epsilon,
                site_correlation=site_correlation, window_index=bins.window_index,
            )
            emissions = built.raw
            # the builder's table maps can leave this thread on a narrower team: re-read the task's share before the
            # batch's child-read and source-chain kernels (parallel over samples)
            claim_threads()
            if built.initial.shape[1] == 1:
                reads.append(child_reads.scalar_batch(last - first))
            else:
                read = built
                site_parts = _site_parts(
                    read_builder, evidence, sites, batch, informative, flags, painted, painting_config,
                    robustness_epsilon, site_correlation, allele_misread,
                )
                reads.append(child_reads.batch_reads(site_parts, markers.site, markers.observed[first:last]))
            del built, flags, informative
        compute = read_sources.batch_laws
        laws = compute(
            emissions, transition, selector, available[first:last],
            replace(markers, gl=markers.gl[first:last], observed=markers.observed[first:last]),
            read=read, sites=site_parts, component_index=component_index, sample_offset=first,
        )
        pair_mass[first:last] = laws["pair_mass"]
        pi[first:last] = laws["pi"]
        for name, array in flows.items():
            array[first:last] = laws[name]
        background_alt[first:last] = laws["background_alt"]
        del laws, emissions, read, site_parts
    laws = SourceLaws(pair_mass, pi, flows["diagonal_flow"], flows["outgoing_flow"], flows["incoming_flow"],
                      background_alt, available)
    if not reads:
        return laws, None
    width = 2 * int(read_builder.minor) + 3
    if read_builder.foreign_read_share:
        width += 1
    return laws, child_reads.join_reads(reads, width)


def _prepare_component(
    index: int,
    painted: ComponentPainting,
    evidence: ContigEvidence,
    painting_config: PaintingParameters,
    robustness_epsilon: float,
    chromosome_map: ChromosomeGeneticMap,
    config: PreparationParameters,
    claim_threads: Callable[[], None],
    *,
    contig: str = "unknown",
    cohort,
    allele_misread: float = 0.0,
    site_correlation: float,
    read_builder: Callable | None = None,
) -> PreparedComponent | None:
    """One component's scoring inputs, or None without observed non-uniform selected evidence."""
    states, bins = painted.states, painted.bins
    sites = _evidence_sites(evidence.positions, states.positions, contig=contig)
    chosen, bin_sizes = selected_markers(states.positions, bins.edges, config.markers_per_bin)
    if not len(chosen):
        return None
    marker_sites = sites[chosen]
    # The children's and candidates' mixed likelihoods at the painting's outlier rate (science.shared.observation).
    raw_gl = gather_likelihoods(evidence.likelihoods, marker_sites)
    gl = mix_likelihoods(
        raw_gl, background_likelihoods(raw_gl, gather_laws(cohort, marker_sites)), robustness_epsilon, allele_misread,
    )
    observed = np.ascontiguousarray(evidence.observed[:, marker_sites])
    if not np.any((gl[..., 0] != gl[..., 1]) | (gl[..., 1] != gl[..., 2])):
        return None
    claim_threads()
    if isinstance(evidence.likelihoods, np.ndarray) and isinstance(evidence.observed, np.ndarray):
        available = _informative_counts(evidence.likelihoods, evidence.observed, sites, INFORMATIVE_GL_SPREAD) >= 1
    else:
        # Availability is an integer count; sum bounded projections in site order.
        counts = np.zeros(evidence.n_samples, np.int64)
        size = (
            likelihood_window_sites(evidence.likelihoods) if not isinstance(evidence.likelihoods, np.ndarray) else 2048
        )
        for left in range(0, len(sites), size):
            selected = sites[left : left + size]
            values = gather_likelihoods(evidence.likelihoods, selected)
            seen = np.ascontiguousarray(evidence.observed[:, selected])
            counts += _informative_counts(values, seen, np.arange(len(selected), dtype=np.int64), INFORMATIVE_GL_SPREAD)
            del values, seen
        available = counts >= 1
    transition = HammingTransition(painted.transitions.reset, painted.transitions.destination)
    # Which parental homologue is transmitted changes between adjacent bin centres when an odd number of
    # crossovers falls between them: one meiosis's Haldane recombination fraction, kept within [floor, 1/2].
    theta = np.clip(
        haldane_fraction(chromosome_map.interval_morgans(bins.centers[:-1], bins.centers[1:])),
        SELECTOR_SWITCH_FLOOR,
        0.5,
    )
    named_alleles = np.ascontiguousarray(states.named_alleles[:, chosen])
    background_frequency = np.ascontiguousarray(np.asarray(states.background_frequency, dtype=np.float64)[chosen])
    markers = read_sources.MarkerInputs(
        state_alt=projection.marker_state_alt(named_alleles, background_frequency),
        gl=gl, observed=observed,
        site=np.asarray(chosen, dtype=np.int64), bin_sizes=bin_sizes,
    )
    laws, reads = _source_laws(
        painted, evidence, sites, markers, painting_config, robustness_epsilon, transition, theta, available,
        claim_threads, index, cohort, site_correlation, read_builder, allele_misread=allele_misread,
    )
    state_classes, label_error = posterior_labels(painted, named_alleles, bin_sizes)
    return PreparedComponent(
        component_index=index,
        named_alleles=named_alleles,
        bin_sizes=bin_sizes,
        # Classes called anywhere in the whole component (before marker subsampling) are anchored.
        anchored_states=np.concatenate((np.any(states.named_alleles >= 0, axis=1), [False])),
        transition=transition,
        sources=laws,
        robustness_epsilon=float(robustness_epsilon),
        selector_switch_probability=np.ascontiguousarray(theta),
        genotype_likelihoods=gl,
        observed=observed,
        state_classes=state_classes,
        selector_fallback_bp=np.ascontiguousarray(
            chromosome_map.fallback_bp(bins.centers[:-1], bins.centers[1:]), dtype=np.float64
        ),
        # The label posterior's per-bin probabilities that the released labels are wrong (A9, A10, PD29), tracks in
        # the order of state_classes (posterior_labels).
        label_error=label_error,
        child_reads=reads,
        background_frequency=background_frequency,
        # the painting's estimated panel-error chain (a sample's copy locally not its row's), per bin edge in bp
        panel_error_share=float(painted.transitions.error_share),
        panel_error_edges=np.ascontiguousarray(
            painting_hmm.fidelity_table(
                np.diff(np.asarray(bins.centers, dtype=np.float64)),
                float(painted.transitions.error_share),
                float(painted.transitions.error_rate),
            )[:, [0, 1], [1, 0]]
        ),
    )


def posterior_labels(
    painted: ComponentPainting, named_alleles: np.ndarray, bin_sizes: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """(state_classes int16 [N, B, 2], label_error float32 [N, B, 3] or None): the released painted classes the
    junction schedules read (PS19; -1 where a track is not released, is BACKGROUND or names an unanchored class) and
    the label posterior's probabilities that they are wrong (A9, A10, PD29; 4.36).

    The posterior is the release chain's stored label pair masses (``pair_states`` / ``pair_masses``, the
    PAIR_MASS_TOP largest faithful unordered pairs): a bin's true label pair is one of those pairs with its mass, or,
    with the remainder 1 - sum of the masses, any other pair or a panel-error copy; a BACKGROUND or unanchored label
    carries no founder class. Labels compare as the schedule compares them, by bin-local class at the selected markers
    (junctions.local_classes: equal alleles at every selected marker of the bin are one class). With c_0, c_1 the
    released labels' local classes: u = 1 - the mass of pairs whose classes are the multiset {c_0, c_1}; for
    c_0 != c_1, v_t = 1 - the mass of pairs carrying c_t; for c_0 = c_1 = c, v_0 = v_1 = 1 - (1/2) sum of mass x
    copies of c (the expected share of the two copies that is wrong, dosage-aware). The remainder carries no class,
    so it counts as error mass: a wrong label's class goes wherever each consumer's error law sends it. NaN where a
    label is unknown (the consumers emit nothing there: bins below the release stay silent, docs/methods/pedigree.md
    #label-posterior).

    A product without pair masses (fixtures) keeps the painting's label-error statistic."""
    unknown = (painted.status == _BACKGROUND_STATUS) | (painted.status == _UNANCHORED_STATUS)
    released = np.where(unknown, -1, painted.classes).astype(np.int64)                  # [N, 2, B]
    state_classes = np.ascontiguousarray(np.transpose(released, (0, 2, 1)).astype(np.int16))   # [N, B, 2]
    if painted.pair_masses is None or painted.pair_states is None:
        return state_classes, (None if painted.label_error is None
                               else np.ascontiguousarray(painted.label_error, dtype=np.float32))
    states = painted.states
    n_classes = int(states.n_classes)
    anchored = np.concatenate((np.asarray(states.anchored, dtype=np.bool_), [False]))  # [S], BACKGROUND last
    sizes = np.asarray(bin_sizes, dtype=np.int64)
    stops = np.cumsum(sizes).astype(np.int64)
    local = junctions.local_classes(np.asarray(named_alleles, dtype=np.int8), stops - sizes, stops)  # [B, C]
    n_samples, n_bins = released.shape[0], released.shape[2]
    # each state's local class per bin; BACKGROUND and unanchored classes match no label
    keys = np.full((n_bins, n_classes + 1), -1, dtype=np.int64)
    keys[:, :n_classes] = np.where(anchored[None, :n_classes], local, -1)
    columns = np.arange(n_bins)[None, :]
    labels = np.minimum(np.maximum(released, 0), n_classes)
    k0, k1 = keys[columns, labels[:, 0]], keys[columns, labels[:, 1]]
    c0 = np.where((released[:, 0] >= 0) & (k0 >= 0), k0, -2)                                # [N, B]; -2: no class
    c1 = np.where((released[:, 1] >= 0) & (k1 >= 0), k1, -2)
    pair_states = np.asarray(painted.pair_states, dtype=np.int64)                        # [N, B, P, 2]
    mass = np.nan_to_num(np.asarray(painted.pair_masses, dtype=np.float64), nan=0.0)      # [N, B, P]
    k1 = keys[columns[..., None], np.minimum(pair_states[..., 0], n_classes)]
    k2 = keys[columns[..., None], np.minimum(pair_states[..., 1], n_classes)]
    a, b = c0[..., None], c1[..., None]
    pair = (mass * (((k1 == a) & (k2 == b)) | ((k1 == b) & (k2 == a)))).sum(axis=2)
    first = (mass * ((k1 == a) | (k2 == a))).sum(axis=2)
    second = (mass * ((k1 == b) | (k2 == b))).sum(axis=2)
    dose = (mass * ((k1 == a).astype(np.float64) + (k2 == a))).sum(axis=2)
    same = c0 == c1
    error = np.empty((n_samples, n_bins, 3), dtype=np.float64)
    error[..., 0] = 1.0 - pair
    error[..., 1] = np.where(same, 1.0 - 0.5 * dose, 1.0 - first)
    error[..., 2] = np.where(same, 1.0 - 0.5 * dose, 1.0 - second)
    np.clip(error, 0.0, 1.0, out=error)
    known = (c0 >= 0, c1 >= 0)
    error[..., 0][~(known[0] & known[1])] = np.nan
    error[..., 1][~known[0]] = np.nan
    error[..., 2][~known[1]] = np.nan
    return state_classes, np.ascontiguousarray(error, dtype=np.float32)


def prepare_chromosome(
    painting: Painting,
    evidence: ContigEvidence,
    chromosome_map: ChromosomeGeneticMap,
    config: PreparationParameters,
    claim_threads: Callable[[], None] = lambda: None,
    *,
    read_builder: Callable | None = None,
) -> PreparedChromosome:
    """Prepared components of one contig from its painting (ChromosomePainting) and evidence
    (ContigEvidence, all samples), and the contig's configured
    material (configured_morgans: m(L) - m(0) of ChromosomeGeneticMap.cumulative_morgans, L its last evidence
    position: the configured map and its fallback-rate tails, fixed before any genotype is read). ``read_builder``:
    the painting's read-state emission builder over scalar_emissions (painting.read_inputs.ReadEmissionBuilder, made
    by the stage when the painting carries the read state; None without it: one read class)."""
    if read_builder is None and int(painting.parameters.read_classes) > 1:
        # never a silent single class: the painting's read state needs its builder (a scalar control states
        # read_classes = 1 on the painting it passes)
        raise InputError(f"{painting.contig}: the painting carries the read state (read_classes "
                         f"{painting.parameters.read_classes}); the source chain needs its read builder")
    configured = configured_morgans(chromosome_map, evidence.positions)
    site_correlation = path_correlation(painting)
    cohort = (read_builder.cohort if read_builder is not None
              else painting_cohort(painting, evidence.positions, evidence.loo_frequencies))
    prepared = []
    for index, painted in enumerate(painting.components):
        if painted.states.n_sites == 0 or painted.bins.n_bins == 0:
            continue
        claim_threads()
        component = _prepare_component(
            index,
            painted,
            evidence,
            painting.parameters,
            painting.robustness_epsilon,
            chromosome_map,
            config,
            claim_threads,
            contig=painting.contig, cohort=cohort, allele_misread=painting.allele_misread,
            site_correlation=site_correlation,
            read_builder=read_builder,
        )
        if component is not None:
            prepared.append(component)
    return PreparedChromosome(
        painting.contig, len(painting.components), tuple(prepared), None if prepared else OMITTED, configured,
        search_alleles_reversed=evidence.search_alleles_reversed,
    )


def configured_morgans(chromosome_map: ChromosomeGeneticMap, positions: np.ndarray) -> float:
    """Working-map Morgans of [0, L] for a contig whose last evidence position is L (0 without evidence):
    m(L) - m(0), m = ChromosomeGeneticMap.cumulative_morgans (DESIGN_417 rev 4, S10). The VCF header length is
    not recorded in any checkpoint the pedigree stage reads, so L is always the last evidence position (the
    rule's fallback); it depends on the site set, not on any dyad's genotypes."""
    if not len(positions):
        return 0.0
    last = float(np.max(positions))
    return float(chromosome_map.cumulative_morgans(last) - chromosome_map.cumulative_morgans(0.0))
