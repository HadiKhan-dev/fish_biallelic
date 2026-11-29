"""Orchestrate painting progress, sample blocks and component cache residency."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any, Protocol

import numpy as np

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.painting import ComponentPainting, LabelContinuity, Painting
from ...contracts.panels import ComponentPanel, relabel_rows
from ...contracts.payload import from_payload, to_payload
from ...core import ties
from ...core.errors import InvariantError
from ...engine.cpu import claim_threads, thread_budget
from ...engine.memory import MEMORY_SOFT_FRACTION, current_governor
from ...engine.runtime import affinity_cpus, memory_pressure
from ...science.painting import emissions, fidelity
from ...science.painting.emissions import ArraySource, EmissionBuilder
from ...science.painting.label_continuity import relabel_component
from ...science.painting.read_decode import DENSE_MAX_WIDTH
from ...science.painting.read_inputs import bind_panel_labels
from ...science.painting.parameters import (
    EMISSION_CACHE_MAX_BYTES, LABEL_ERROR_CORRELATION, READ_STATE_BATCH_BYTES, READ_TABLE_CACHE_BYTES, PaintingParameters,
)
from ...science.painting.run import (ComponentDecoding, PaintingEvidence, _raw_batches,
                                      component_model, decoding_grid, decoding_model, decode_batch, release_component)
from ...science.painting.states import PaintingStates, build_states, build_bins
from ...science.painting.transitions import PaintingTransitions

class PaintingProgress(Protocol):
    """Checkpoint records of one painting derivation (the stage binds them to the store): ``load`` returns a saved
    payload or None, ``save`` publishes one atomically. Keys are relative to the painting."""

    def load(self, key: str) -> Any | None: ...

    def save(self, key: str, payload: Any) -> None: ...


# Sample blocks are fixed across CPU-sized batches so another node can reuse every complete block.
PROGRESS_BLOCK_SAMPLES = 16


def _packed_bytes(panel, samples, config):
    states, bins = decoding_grid(panel, config)
    return 8 * samples * (states.n_states * (states.n_states + 1) // 2) * bins.n_bins


def _compose_maps(base, row_maps):
    """Founder maps of a panel relabelled by ``row_maps`` from one whose founders map by ``base`` (None: identity)."""
    row_maps = np.asarray(row_maps, dtype=np.int64)
    return row_maps if base is None else np.take_along_axis(np.asarray(base, dtype=np.int64), row_maps, axis=1)


def _read_state(builder: Any) -> tuple[Any, np.ndarray | None]:
    """(the read-state builder behind ``builder`` (science.painting.read_inputs.ReadEmissionBuilder; None for the
    emissions without read state), the ``columns`` keyword bound around it)."""
    columns = None
    while isinstance(builder, partial):
        columns = builder.keywords.get("columns", columns)
        builder = builder.func
    return (builder if hasattr(builder, "sample_bytes") else None), columns


def _decoder_bytes(states: PaintingStates, n_bins: int) -> int:
    """Per-sample working bytes of the chain's estimation and decoding (module docstring)."""
    n_track = states.n_states + int(np.sum(states.anchored))
    return max(
        1, 40 * n_track * n_track * n_bins + 16 * states.n_states * states.n_states * n_bins + 24 * states.n_sites
    )


def _read_headroom(requested: int) -> int:
    """The part of live job headroom available to this task's current CPU share."""
    pressure = memory_pressure()
    governor = current_governor()
    if pressure is None:
        if governor is None:
            return READ_STATE_BATCH_BYTES
        used, limit = governor.pressure_sample()
        available = limit - used
    else:
        used, limit, available = pressure
        if governor is not None:
            limit = min(limit, governor.limit)
        # The governor's effective use (MemoryGovernor._sample_pressure): memory_pressure reports no working set
        # without a memory cgroup, where what the host lacks against the limit is the use to keep the reserve from.
        used = max(used, limit - available)
    budget = thread_budget()
    affinity = affinity_cpus()
    granted = requested if budget is None else budget.threads()
    headroom = min(available, int(MEMORY_SOFT_FRACTION * limit) - used)
    return max(0, headroom * min(granted, affinity) // affinity)


# The dense route keeps a batch at least 1/DENSE_TEAM_FACTOR of the walk's batch: its per-pass chain is 20-80x faster
# than the site walk at the release designs' width (W = 12, about 100 sites a bin), so it wins whenever it keeps at least
# a quarter of the walk's parallel width; below that the walk at full width is used.
DENSE_TEAM_FACTOR = 4


def _read_batches(builder, selected, states, bins, samples, requested, extra_strengths, budget):
    """Size a build, the retained fit, and the optional handoff of all fit inputs to decode."""
    labels, count = states.n_states, bins.n_bins
    maximum = max(1, min(samples, requested))
    own = 2 * builder.minor + 3
    # Fit and decode can tile the same sites differently, so at most two sets of parts can be added.
    parts = 16 * samples * len(selected) * (own * own + 5 * own)
    cache_growth = min(parts, max(0, builder.cache_bytes - builder.cache_statistics()["bytes"]))
    cache_growth += READ_TABLE_CACHE_BYTES
    headroom = max(0, _read_headroom(requested) - cache_growth)
    fit_bytes = builder.fit_bytes(selected, labels, count)
    masks = 2 * len(selected)
    chain_bytes = _decoder_bytes(states, count)
    scalar = 8 * labels * labels * count
    build_bytes = builder.sample_bytes(selected, labels, count, 0, search=False) + scalar + masks + chain_bytes
    decode_bytes = builder.sample_bytes(selected, labels, count, extra_strengths) + scalar + masks + chain_bytes
    retained = samples * (fit_bytes + masks)
    dense_sample = builder.dense_sample_bytes(labels, count) if hasattr(builder, "dense_sample_bytes") else 0

    def sizes(dense):
        # The batch plan with ``dense`` bytes of compiled bin matrices per sample (0: the site walk). Dense compilation
        # is lazy (disjoint in time from site_parts' depth-chain transients), so a live dense batch competes with the
        # retained tapes and chain history rather than stacking on build transients.
        fit_work = max(build_bytes, fit_bytes + dense + chain_bytes)
        decode_work = max(decode_bytes, (1 + extra_strengths) * fit_bytes + dense + 2 * chain_bytes)
        # At full width one build becomes the retained fit input directly. With chunks there can be an
        # additional copy of the active build, including when some samples need an uncompiled action.
        full = samples <= maximum and samples * fit_work <= headroom
        fits = full or retained + fit_work <= headroom
        work = headroom if full or not fits else headroom - retained
        fit_batch = max(1, min(maximum, work // fit_work))
        decode_batch = max(1, min(maximum, headroom // decode_work))
        # Reserve a build even when the fitted actions survive, since a resume or relabel can miss them.
        reuse = fits and (1 + extra_strengths) * retained + fit_batch * decode_work + budget <= headroom
        if reuse:
            decode_batch = fit_batch
        return fit_batch, decode_batch, fits, work, reuse

    # Route (results are the same either way, equal to rounding): the dense bin matrices when the class width is at most
    # DENSE_MAX_WIDTH (above it they are O(K^4) per bin) and they keep the batch, the chain's only parallel axis, at
    # least 1/DENSE_TEAM_FACTOR of the walk's batch; else the walk at its full batch. The dense bytes are sized against
    # the task's real headroom here, not a fixed cap, so a batch that fits never falls back silently.
    walk = sizes(0)
    width = own + labels
    route = walk
    if dense_sample > 0 and width <= DENSE_MAX_WIDTH:
        dense = sizes(dense_sample)
        if DENSE_TEAM_FACTOR * min(dense[0], dense[1]) >= min(walk[0], walk[1]):
            route = dense
        else:
            dense_sample = 0
    else:
        dense_sample = 0
    fit_batch, decode_batch, fits, work, reuse = route
    if hasattr(builder, "dense_limit"):
        builder.dense_limit = max(fit_batch, decode_batch) * dense_sample
    # A mixed compiled/tape batch can leave unused rows in a coalesced array. Reserve it separately.
    coalesce = max(0, work - retained)
    dense_budget = max(fit_batch * dense_sample, work - fit_batch * (chain_bytes + scalar)) if dense_sample > 0 else 0
    return fit_batch, decode_batch, fits, coalesce, reuse, dense_budget


def decode_component(
    panel: ComponentPanel,
    likelihoods: ArraySource,
    observed: ArraySource,
    evidence_sites: np.ndarray,
    config: PaintingParameters,
    genetic_map: ChromosomeGeneticMap,
    *,
    model: fidelity.ChainModel | None,
    robustness_epsilon: float,
    site_correlation: float,
    confidence_model: fidelity.ChainModel | None = None,
    label_model: fidelity.ChainModel | None = None,
    emission_cache_bytes: int = EMISSION_CACHE_MAX_BYTES,
    batch_samples: int = 1,
    reverse: bool,
    emission_builder: EmissionBuilder | None = None,
    progress: PaintingProgress | None = None,
    progress_key: str = "",
    label_errors: bool = False,
    fit_emissions: dict | None = None,
) -> ComponentDecoding:
    """Decode every sample of one component (all samples of ``likelihoods``).

    ``fit_emissions`` holds this panel's retained batches by fitted strength and sample start.

    ``progress``: optional records of finished sample batches under ``progress_key`` (the stage's checkpoint store,
    bound to this painting's derivation). A restored batch is not decoded again; the packed-emission cache is then
    left out (a cache, never a result), so later stages rebuild those emissions.

    ``evidence_sites`` int64[L] maps the panel's sites to the evidence site axis (``panel.site_indices()``).
    ``model``: the component's copying model at the path strength ``site_correlation`` (component_model; required for
    nonempty bins): it decodes. ``confidence_model``: None when the run's two strengths are equal; else the copying
    model fitted at the confidence strength (its ``site_correlation``): the release posteriors, the published
    ``PaintingTransitions.site_correlation`` and the packed emission cache (what later stages read) are then at the
    confidence strength. The packed tempered label
    emissions are kept when they fit ``emission_cache_bytes``. ``reverse``: the run's tie-convention reversal
    (TieSettings.reverse), required so that no caller falls back to the forward convention by omission.
    ``label_errors``: also the label-error statistic of the decoded labels (fidelity.label_errors; the reference
    painting, ADVICE2 11.1), read from the chain at the label-error strength (parameters.LABEL_ERROR_CORRELATION, the
    untempered chain): from the release pass when the release chain is at that strength, else from a second pass
    over that strength's emissions (the path emissions rescaled by emissions.confidence_scale, with the read state's
    matrices at its weights) and ``label_model``, the copying model fitted at it (required when the strength differs
    from both run strengths). The labels, their release and the packed emissions do not depend on it.
    """
    n_samples = likelihoods.shape[0]
    states, bins = decoding_grid(panel, config)
    n_states = states.n_states
    n_bins = bins.n_bins
    if n_bins == 0:
        empty_grid = np.zeros((n_samples, 2, 0), dtype=np.int32)
        no_edges = np.zeros(0, dtype=np.float64)
        return ComponentDecoding(
            states=states,
            bins=bins,
            transitions=PaintingTransitions(
                n_states,
                no_edges,
                no_edges.copy(),
                no_edges.copy(),
                site_correlation=float(site_correlation),
            ),
            local_keys=np.zeros((0, n_states), dtype=np.int32),
            eligible=np.zeros(n_samples, dtype=np.bool_),
            paths=empty_grid,
            masks=np.zeros((n_samples, 2, 0), dtype=np.int64),
            switch_counts=np.zeros(n_samples, dtype=np.int64),
            support=np.zeros((n_samples, 2, 0), dtype=np.bool_),
            packed_emissions=None,
            batch_size=0,
            working_memory_bytes=0,
            qf=np.zeros((n_samples, 0)),
            qaf=np.zeros((n_samples, 0)),
            model=None,
            label_error=np.zeros((n_samples, 0, 3), dtype=np.float32) if label_errors else None,
        )
    if model is None:
        raise InvariantError("a nonempty painting component requires its assembled-panel model")
    capable, transitions, local_keys, public_ids, sites = decoding_model(
        states, bins, evidence_sites, genetic_map, model
    )
    group = config.reference_snps_per_bin // config.snps_per_bin
    if confidence_model is not None:
        transitions = replace(transitions, site_correlation=float(confidence_model.site_correlation))
    # The label-error statistic's chain: a pass of its own when its strength differs from the release chain's, with
    # emissions of its own when it differs from the path strength too.
    release_correlation = float(site_correlation if confidence_model is None else confidence_model.site_correlation)
    label_pass = bool(label_errors) and float(LABEL_ERROR_CORRELATION) != release_correlation
    label_scaled = label_pass and float(LABEL_ERROR_CORRELATION) != float(site_correlation)
    if label_scaled and label_model is None:
        raise InvariantError("the label-error statistic needs the copying model fitted at the label-error strength")

    n_packed = n_states * (n_states + 1) // 2
    packed_bytes = 8 * n_samples * n_packed * n_bins
    fixed_bytes = packed_bytes if packed_bytes <= emission_cache_bytes else 0
    bytes_per_sample = _decoder_bytes(states, n_bins) + (8 * n_states * n_states * n_bins if label_scaled else 0)
    read_state, columns = _read_state(emission_builder)
    if label_scaled and read_state is not None and read_state.label_correlation is None and n_states > 1:
        # Refused here, whatever the memory budget decides about retaining fitted emissions: the per-batch check
        # below sees only rebuilt batches.
        raise InvariantError("the emission builder carries no label-error strength (stage_builder)")
    if read_state is not None:      # the batch's read matrices, label-independent parts and their transient inputs
        selected = emissions.contig_columns(np.asarray(evidence_sites, dtype=np.int64)[states.site_indices], columns)
        bytes_per_sample += read_state.sample_bytes(
            selected, n_states, n_bins, int(confidence_model is not None) + int(label_scaled)
        )
    packed = np.empty((n_samples, n_packed, n_bins)) if fixed_bytes else None
    size = max(1, min(n_samples, int(batch_samples)))
    budget = fixed_bytes + size * bytes_per_sample

    paths = np.empty((n_samples, 2, n_bins), dtype=np.int32)
    masks = np.empty((n_samples, 2, n_bins), dtype=np.int64)
    switch_counts = np.zeros(n_samples, dtype=np.int64)
    qf = np.empty((n_samples, n_bins))
    qaf = np.empty((n_samples, n_bins))
    support = np.empty((n_samples, 2, n_bins), dtype=np.bool_)
    eligible = np.empty(n_samples, dtype=np.bool_)
    label_error = np.full((n_samples, n_bins, 3), np.nan, dtype=np.float32) if label_errors else None
    laws = np.empty((n_samples, states.n_sites, 2), dtype=np.float32)
    occupancy = np.empty((n_samples, n_bins, n_states), dtype=np.float32)
    site_bin = np.repeat(np.arange(n_bins, dtype=np.int64), bins.stops - bins.starts)
    dosage_inputs = (site_bin, np.vstack((states.alt_probability(), states.background_frequency)))
    budget += laws.nbytes + occupancy.nbytes
    # Progress records hold fixed blocks of PROGRESS_BLOCK_SAMPLES samples, so their keys and contents do not depend on
    # the CPU-sized decode batch: a run and its shell workflow publish the same records, and a resume on another node
    # reuses every block it finds. A batch is skipped when all its samples were restored.
    done = np.zeros(n_samples, dtype=np.bool_)
    saved_blocks: set[int] = set()
    restored = set()
    if progress is not None:
        for block in range(0, n_samples, PROGRESS_BLOCK_SAMPLES):
            saved = progress.load(f"{progress_key}/decode/{block}")
            if saved is None:
                continue
            end = min(block + PROGRESS_BLOCK_SAMPLES, n_samples)
            paths[block:end], masks[block:end] = saved["paths"], saved["masks"]
            switch_counts[block:end], qf[block:end], qaf[block:end] = saved["switches"], saved["qf"], saved["qaf"]
            support[block:end], eligible[block:end] = saved["support"], saved["eligible"]
            if label_error is not None:
                label_error[block:end] = saved["label_error"]
            laws[block:end] = saved["genotype_laws"]
            occupancy[block:end] = saved["label_occupancy"]
            done[block:end] = True
            saved_blocks.add(block)
        restored = {start for start in range(0, n_samples, size) if done[start : min(start + size, n_samples)].all()}
    if done.any():
        packed = None
    fit_emissions = {} if fit_emissions is None else fit_emissions
    path_fit = fit_emissions.get(float(site_correlation))
    from_fit = bool(path_fit)
    if from_fit:
        for done_start in restored:
            path_fit.pop(done_start, None)
            for held in fit_emissions.values():
                if held is not path_fit:
                    held.pop(done_start, None)
        batches = (path_fit.pop(start) for start in list(path_fit))
    else:
        batches = _raw_batches(
            states, bins, likelihoods, observed, sites, config, size, emission_builder, robustness_epsilon,
            site_correlation, skip=restored,
        )()
    for raw, batch_eligible, start, stop, informative, batch_observed in batches:
        if from_fit and thread_budget() is not None:
            claim_threads()
        confident = None
        scalar = raw.raw if hasattr(raw, "path_only") else raw          # the label emissions (read state: the scalar part)
        if confidence_model is not None:
            scaled = scalar * emissions.confidence_scale(
                informative, bins.starts, site_correlation, confidence_model.site_correlation, group
            )[:, None, :]
            held = fit_emissions.get(float(confidence_model.site_correlation))
            if held:
                held_batch = held.pop(start)[0] if held is not path_fit else raw
                confident = held_batch.with_raw(scaled)
            else:
                confident = raw.at_confidence(scaled) if hasattr(raw, "path_only") else scaled
        label = None
        if label_pass and not label_scaled:
            label = (model, raw)                    # the label-error strength is the path strength
        elif label_scaled:
            labelled = scalar * emissions.confidence_scale(
                informative, bins.starts, site_correlation, LABEL_ERROR_CORRELATION, group
            )[:, None, :]
            if hasattr(raw, "path_only"):
                held = fit_emissions.get(float(LABEL_ERROR_CORRELATION))
                if held:
                    held_batch = held.pop(start)[0] if held is not path_fit else raw
                    labelled = held_batch.with_raw(labelled)
                elif raw.label is None and raw.initial.shape[-1] > 1:
                    raise InvariantError("the emission builder carries no label-error strength (stage_builder)")
                else:
                    labelled = raw.at_label(labelled)
            label = (label_model, labelled)
        if packed is not None:
            # later stages (pedigree, family phase) read the emissions without read state (the scalar part)
            emissions.pack_emissions(scalar if confident is None else (confident.raw if hasattr(confident, "path_only")
                                     else confident), packed, start, n_states)
        decoded = decode_batch(
            raw, batch_eligible, batch_observed, informative, states, bins, model, capable,
            local_keys, public_ids, config, reverse=reverse,
            confidence=None if confident is None else (confidence_model, confident), errors=label_errors,
            label=label, genotypes=dosage_inputs,
        )
        batch_paths, batch_masks, batch_switches, batch_qf, batch_qaf, batch_support = decoded[:6]
        laws[start:stop], occupancy[start:stop] = decoded[-1]
        if label_error is not None:
            label_error[start:stop, :, 0] = decoded[6]
            label_error[start:stop, :, 1:] = np.transpose(decoded[7], (0, 2, 1))
        del confident, label
        qf[start:stop], qaf[start:stop] = batch_qf, batch_qaf
        del raw
        paths[start:stop] = batch_paths
        masks[start:stop] = batch_masks
        switch_counts[start:stop] = batch_switches
        support[start:stop] = batch_support
        eligible[start:stop] = batch_eligible
        done[start:stop] = True
        if progress is not None:
            first_block = start - start % PROGRESS_BLOCK_SAMPLES
            for block in range(first_block, stop, PROGRESS_BLOCK_SAMPLES):
                end = min(block + PROGRESS_BLOCK_SAMPLES, n_samples)
                if block in saved_blocks or not done[block:end].all():
                    continue
                progress.save(
                    f"{progress_key}/decode/{block}",
                    dict(
                        paths=paths[block:end],
                        masks=masks[block:end],
                        switches=switch_counts[block:end],
                        qf=qf[block:end],
                        qaf=qaf[block:end],
                        support=support[block:end],
                        eligible=eligible[block:end],
                        genotype_laws=laws[block:end],
                        label_occupancy=occupancy[block:end],
                        **({} if label_error is None else dict(label_error=label_error[block:end])),
                    ),
                )
                saved_blocks.add(block)
    return ComponentDecoding(
        states=states,
        bins=bins,
        transitions=transitions,
        local_keys=local_keys,
        eligible=eligible,
        paths=paths,
        masks=masks,
        switch_counts=switch_counts,
        support=support,
        packed_emissions=packed,
        batch_size=size,
        working_memory_bytes=budget,
        qf=qf,
        qaf=qaf,
        model=model,
        label_error=label_error,
        genotype_laws=laws,
        label_occupancy=occupancy,
    )


def _component_sources(
    panel: ComponentPanel,
    likelihoods: ArraySource,
    observed: ArraySource,
    sites: np.ndarray,
    config: PaintingParameters,
    budget: int,
) -> tuple[tuple[Any, Any, np.ndarray, np.ndarray | None], int]:
    """((likelihoods, observed, panel-site map, contig columns) to build the component's emissions from, the emission
    budget left).

    When the evidence offers resident copies (resident_columns), the component's evidence at its panel
    sites (each sample's genotype-likelihood codes and its likelihood dictionary, far smaller than the emissions) is
    read once into memory, charged to the budget, whenever the copying-model estimate and the decode keep the packed
    emissions they would keep without it (or could not keep them anyway). Every emission build of the component, the
    estimate's, label continuity's and the decode's, is then a parallel in-memory gather and emission kernel instead
    of a serial read of the stored evidence. The values are the same. The panel-site map then indexes the copy, and
    the contig columns (the copy's column -> contig evidence column; None without a copy) are what contig-wide
    per-site arrays such as the cohort frequencies are read at (emissions.contig_columns)."""
    unchanged = (likelihoods, observed, sites, None), budget
    if not (hasattr(likelihoods, "resident_columns") and hasattr(observed, "resident_columns")):
        return unchanged
    states = build_states(panel.positions, panel.inference, panel.kept)
    bins = build_bins(states.positions, config.snps_per_bin, config.reference_snps_per_bin)
    if bins.n_bins == 0:
        return unchanged
    packed = 8 * likelihoods.shape[0] * (states.n_states * (states.n_states + 1) // 2) * bins.n_bins
    copy_bytes = likelihoods.resident_bytes(len(sites)) + observed.resident_bytes(len(sites))
    if copy_bytes + (packed if packed <= budget else 0) > budget:
        return unchanged
    copy = likelihoods.resident_columns(sites)
    resident = (
        copy,
        observed.resident_columns(sites, copy),
        np.arange(len(sites), dtype=np.int64),
        np.asarray(sites, dtype=np.int64),
    )
    return resident, budget - copy_bytes


def paint_chromosome(
    panels: tuple[ComponentPanel, ...],
    evidence: PaintingEvidence,
    config: PaintingParameters,
    genetic_map: ChromosomeGeneticMap,
    *,
    batch_samples: int = 1,
    reverse: bool,
    emission_cache_bytes: int = EMISSION_CACHE_MAX_BYTES,
    census_sink: Callable[[ties.TieCensus], None] | None = None,
    emission_builder: EmissionBuilder | None = None,
    model_sink: Callable[[int, fidelity.ChainModel | None], None] | None = None,
    progress: PaintingProgress | None = None,
    label_continuity: tuple[LabelContinuity, ...] | None = None,
    robustness_epsilon: float,
    allele_misread: float = 0.0,
    site_correlation: float,
    confidence_correlation: float | None = None,
    label_errors: bool = False,
    label_maps: tuple[np.ndarray | None, ...] | None = None,
) -> Painting:
    """Label continuity, then the painting of every component of one chromosome.

    ``panels``: the final assembly's ComponentPanels in genomic order;
    ``evidence``: the contig's evidence (all samples); ``genetic_map``: the
    contig's ChromosomeGeneticMap; ``reverse``: the run's tie-convention reversal (TieSettings.reverse), required.
    Numba kernels use the caller's thread team. ``site_correlation`` is the run's path strength (model fit, label
    continuity and decoding); ``confidence_correlation`` (None = the same) is the run's confidence strength: a second
    fit of the copying model at that strength gives the release posteriors, and later stages read emissions at it.
    A supplied label_continuity fixes the fine painting's
    row outcome: apply it before fitting this resolution's own chain and do not search again. ``emission_builder``
    (None: resident tempered emissions under the evidence's own cohort law, ``evidence.loo_frequencies``).
    ``label_maps``: per component, the founder row maps (int[A, K]: founder k carries founder maps[a, k] in atomic span
    a) of ``panels`` relative to the panels the read state's donor law is stored for (None: the same founders; the
    refit repaint passes its painting's relabelling). Every build reads the donor law in the label order of the panel
    it paints (ReadEmissionBuilder.bind_labels), through label continuity's relabelling as well.
    """
    if emission_builder is None:
        emission_builder = partial(emissions.tempered_emissions, cohort=evidence.loo_frequencies,
                                   allele_misread=allele_misread)
    likelihoods = evidence.likelihoods
    observed = evidence.observed
    epsilon = robustness_epsilon
    cache_remaining = max(0, int(emission_cache_bytes))
    components: list[ComponentPainting] = []
    continuity: list[LabelContinuity] = []
    # The label-error statistic's own copying model (parameters.LABEL_ERROR_CORRELATION, the untempered chain): fitted
    # when the reference painting reads the statistic and its strength differs from both run strengths.
    release_correlation = float(site_correlation if confidence_correlation is None else confidence_correlation)
    label_strength = bool(label_errors) and float(LABEL_ERROR_CORRELATION) not in (
        float(site_correlation), release_correlation
    )
    for component_index, panel in enumerate(panels):
        maps = None if label_maps is None else label_maps[component_index]
        if label_continuity is not None:
            outcome = label_continuity[component_index]
            if outcome.accepted:
                panel = relabel_rows(panel, outcome.row_maps)
                maps = _compose_maps(maps, outcome.row_maps)
        # The donor law in this panel's label order for every build of the component.
        bind_panel_labels(emission_builder, panel, maps)
        (component_likelihoods, component_observed, sites, columns), budget = _component_sources(
            panel, likelihoods, observed, panel.site_indices(), config, cache_remaining
        )
        # From a resident copy the builder reads contig-wide per-site arrays at the copy's contig columns.
        builder = emission_builder if columns is None else partial(emission_builder, columns=columns)
        component_batch = fit_batch = batch_samples
        fit_workspace = READ_STATE_BATCH_BYTES
        hold_fit = None
        reuse = False
        dense_budget = 0
        fit_emissions = {}
        read_state, _ = _read_state(emission_builder)
        confidence = release_correlation != float(site_correlation)
        def plan(fit_panel):
            states, bins = decoding_grid(fit_panel, config)
            if not bins.n_bins:
                return batch_samples, batch_samples, None, READ_STATE_BATCH_BYTES, False, 0
            selected = emissions.contig_columns(np.asarray(sites, dtype=np.int64)[states.site_indices], columns)
            return _read_batches(
                read_state, selected, states, bins, component_likelihoods.shape[0], batch_samples,
                int(confidence) + int(label_strength), budget,
            )

        if read_state is not None:
            fit_batch, component_batch, hold_fit, fit_workspace, reuse, dense_budget = plan(panel)

        def _evict_dense(fit_panel):
            if read_state is None or not fit_emissions or dense_budget <= 0:
                return
            states, bins = decoding_grid(fit_panel, config)
            incoming = component_likelihoods.shape[0] * read_state.dense_sample_bytes(states.n_states, bins.n_bins)
            if incoming <= 0:
                return
            live = sum(
                b[0].dense_bytes for held in fit_emissions.values() for b in held.values()
                if hasattr(b[0], "dense_bytes")
            )
            if live + incoming > dense_budget:
                for held in fit_emissions.values():
                    for batch in held.values():
                        if hasattr(batch[0], "drop_dense"):
                            batch[0].drop_dense()

        def fit(fit_panel, correlation):
            _evict_dense(fit_panel)
            held = {}

            def keep(batch):
                held[batch[2]] = batch

            if reuse:
                fit_emissions[float(correlation)] = held
            return component_model(
                fit_panel, component_likelihoods, component_observed, sites, config, genetic_map,
                robustness_epsilon=epsilon, site_correlation=float(correlation), batch_samples=fit_batch,
                cache_emissions=(
                    _packed_bytes(fit_panel, component_likelihoods.shape[0], config) <= budget
                    if hold_fit is None else hold_fit
                ),
                emission_builder=builder, fit_workspace_bytes=fit_workspace, emission_sink=keep if reuse else None,
                dense_budget_bytes=dense_budget if dense_budget > 0 else None,
            )

        # Progress records (resume after an interruption): the copying model, the label-continuity outcome and each
        # decoded sample batch, each published as soon as it is final and bound to this painting's derivation.
        saved = None if progress is None else progress.load(f"c{component_index}/model")
        if saved is not None:
            model = None if saved["model"] is None else from_payload(fidelity.ChainModel, saved["model"])
        else:
            model = fit(panel, site_correlation)
            if progress is not None:
                progress.save(f"c{component_index}/model", dict(model=None if model is None else to_payload(model)))
        if model_sink is not None:
            model_sink(component_index, model)
        saved = None if progress is None else progress.load(f"c{component_index}/continuity")
        if label_continuity is not None:
            painted = panel
        elif saved is not None:
            outcome = from_payload(LabelContinuity, saved["outcome"])
            painted = relabel_rows(panel, outcome.row_maps) if outcome.accepted else panel
            if outcome.accepted:
                bind_panel_labels(emission_builder, painted, outcome.row_maps, relative=True)
        else:
            painted, outcome = relabel_component(
                panel,
                component_likelihoods,
                component_observed,
                sites,
                config,
                genetic_map,
                model=model,
                robustness_epsilon=epsilon, site_correlation=site_correlation,
                batch_samples=component_batch,
                reverse=reverse,
                census_sink=census_sink,
                emission_builder=builder,
                emission_cache_bytes=budget,
            )
            if progress is not None:
                progress.save(f"c{component_index}/continuity", dict(outcome=to_payload(outcome)))
            if outcome.accepted:
                bind_panel_labels(emission_builder, painted, outcome.row_maps, relative=True)
        if label_continuity is None and outcome.accepted and read_state is not None:
            fit_emissions.pop(float(site_correlation), None)
            fit_batch, component_batch, hold_fit, fit_workspace, reuse, dense_budget = plan(painted)
        confidence_model = None
        if confidence_correlation is not None and float(confidence_correlation) != float(site_correlation):
            saved = None if progress is None else progress.load(f"c{component_index}/confidence_model")
            if saved is not None:
                confidence_model = (
                    None if saved["model"] is None else from_payload(fidelity.ChainModel, saved["model"])
                )
            else:
                confidence_model = fit(painted, release_correlation)
                if progress is not None:
                    progress.save(
                        f"c{component_index}/confidence_model",
                        dict(model=None if confidence_model is None else to_payload(confidence_model)),
                    )
        label_model = None
        if label_strength:
            saved = None if progress is None else progress.load(f"c{component_index}/label_model")
            if saved is not None:
                label_model = None if saved["model"] is None else from_payload(fidelity.ChainModel, saved["model"])
            else:
                label_model = fit(painted, LABEL_ERROR_CORRELATION)
                if progress is not None:
                    progress.save(
                        f"c{component_index}/label_model",
                        dict(model=None if label_model is None else to_payload(label_model)),
                    )
        if (confidence and not fit_emissions.get(release_correlation)) or (
            label_strength and not fit_emissions.get(float(LABEL_ERROR_CORRELATION))
        ):
            # A restored model has no in-memory actions. Rebuild the path batch with its deferred strengths.
            fit_emissions.pop(float(site_correlation), None)
        decoding = decode_component(
            painted,
            component_likelihoods,
            component_observed,
            sites,
            config,
            genetic_map,
            model=model,
            confidence_model=confidence_model,
            label_model=label_model,
            robustness_epsilon=epsilon, site_correlation=site_correlation,
            emission_cache_bytes=budget,
            batch_samples=component_batch,
            reverse=reverse,
            emission_builder=builder,
            progress=progress,
            progress_key=f"c{component_index}",
            label_errors=label_errors,
            fit_emissions=fit_emissions,
        )
        if decoding.packed_emissions is not None:
            cache_remaining -= decoding.packed_emissions.nbytes
        components.append(release_component(painted, decoding, config, census_sink=census_sink))
        continuity.append(outcome)
        # Release-only paths, masks and posterior gates end here, before the next component, as does its resident
        # evidence copy.
        del decoding, fit_emissions, component_likelihoods, component_observed
    return Painting(
        contig=evidence.contig,
        sample_ids=tuple(evidence.sample_ids),
        components=tuple(components),
        label_continuity=tuple(continuity),
        parameters=config,
        robustness_epsilon=epsilon,
        allele_misread=allele_misread,
        emission_divisor=1.0
        + (site_correlation if confidence_correlation is None else confidence_correlation)
        * (config.reference_snps_per_bin - 1),
        path_divisor=1.0 + site_correlation * (config.reference_snps_per_bin - 1),
    )
