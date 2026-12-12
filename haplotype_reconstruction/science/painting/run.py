"""Painting stage: label continuity, then the released painting of every component.

For one chromosome, each assembled component's copying model is first estimated from all its samples (the
ancestry-change rate and the panel-error chain, painting.fidelity.estimate_chain); the component is
then relabelled by label continuity (painting/label_continuity.py) under that model, and painted: every sample is
decoded as a diploid mosaic of the component's trajectory classes plus BACKGROUND, each track copying faithfully or
through a panel-error run, with exact Viterbi and forward-backward recurrences, and the release rule
(painting/release.py) turns the decoding into the typed product. Components are independent HMMs (an unconditional
reset at every assembly break). Painting reads every sample's evidence, including samples the sample-quality QC
keeps out of founder construction.

Explicit sample batches bound the chain workspace (about 40 S'^2 B + 16 S^2 B + 24 L bytes per sample).
The stage supplies whole-bin evidence windows and the thread team. Batches do not change a sample's arithmetic.
Estimator reductions follow sample order across batches. The stage controls emission-cache residency.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.painting import ComponentPainting
from ...contracts.panels import ComponentPanel
from ...contracts.roles import freeze_record_arrays, record_field
from ...core import ties
from ...core.errors import InputError, InvariantError
from . import emissions, fidelity, hmm
from .emissions import ArraySource, EmissionBuilder
from .parameters import MAXIMUM_MASK_STATES, PAIR_MASS_TOP, READ_STATE_BATCH_BYTES, PaintingParameters
from ..shared.parameters import RELEASE_POSTERIOR
from .release import release_tracks, track_members
from .states import PaintingBins, PaintingStates, build_bins, build_states, local_allele_keys
from .transitions import PaintingTransitions, copying_transitions, edge_morgans


class PaintingEvidence(Protocol):
    """All-sample evidence boundary; the stage owns any borrowed source lifetime."""

    @property
    def contig(self) -> str: ...
    @property
    def sample_ids(self) -> tuple[str, ...]: ...
    @property
    def likelihoods(self) -> ArraySource: ...
    @property
    def observed(self) -> ArraySource: ...
    @property
    def loo_frequencies(self) -> np.ndarray: ...


@dataclass(frozen=True)
class ComponentDecoding:
    """The HMM decoding of one component before the release rule.

    paths: int32[N, 2, B] gauge-fixed Viterbi state per track and bin;
    masks: int64[N, 2, B] candidate states per track and bin as bits (the Viterbi
        state, plus the other side inside a switch interval, over both traceback
        conventions);
    switch_counts: int64[N] minimum track changes (the fewer of the two conventions' paths);
    qf, qaf: float64[N, B] the same masses with both tracks copying faithfully (no panel error): the release gate;
    model: the component's copying model (painting.fidelity.ChainModel; None without bins);
    support: bool[N, 2, B] direct read support of each Viterbi track
        (False for ineligible samples);
    batch_size, working_memory_bytes: the sample batching used (execution only).
    Other fields as in :class:`painting.release.ComponentPainting`.
    """

    states: PaintingStates = record_field("state", axes=(), dtype="PaintingStates", units="1")
    bins: PaintingBins = record_field("state", axes=(), dtype="PaintingBins", units="1")
    transitions: PaintingTransitions = record_field("state", axes=(), dtype="PaintingTransitions", units="1")
    local_keys: np.ndarray = record_field("state", axes=("B", "S"), dtype="int32", units="1")
    eligible: np.ndarray = record_field("state", axes=("N",), dtype="bool", units="1")
    paths: np.ndarray = record_field("call", axes=("N", "2", "B"), dtype="int32", units="1")
    masks: np.ndarray = record_field("call", axes=("N", "2", "B"), dtype="int64", units="1")
    switch_counts: np.ndarray = record_field("call", axes=("N",), dtype="int64", units="1")
    support: np.ndarray = record_field("call", axes=("N", "2", "B"), dtype="bool", units="1")
    packed_emissions: np.ndarray | None = record_field(
        "diagnostic", axes=("N", "packed_pairs", "B"), dtype="float64", units="nats"
    )
    batch_size: int = record_field("diagnostic", axes=(), dtype="int", units="1")
    working_memory_bytes: int = record_field("diagnostic", axes=(), dtype="int", units="1")
    qf: np.ndarray = record_field("state", axes=("N", "B"), dtype="float64", units="probability")
    qaf: np.ndarray = record_field("state", axes=("N", "B"), dtype="float64", units="probability")
    model: fidelity.ChainModel | None = record_field("state", axes=(), dtype="fidelity.ChainModel | None", units="1")
    label_error: np.ndarray | None = record_field(
        "state", axes=("N", "B", "3"), dtype="float32", units="probability", default=None, kw_only=True
    )
    """(u, v_0, v_1) per sample and bin (fidelity.label_errors) of the decoded labels; None unless requested."""
    genotype_laws: np.ndarray | None = record_field(
        "state", axes=("N", "L", "2"), dtype="float32", units="probability", default=None, kw_only=True
    )
    pair_states: np.ndarray | None = record_field(
        "state", axes=("N", "B", "P", "2"), dtype="uint8", units="1", default=None, kw_only=True
    )
    """The release chain's PAIR_MASS_TOP largest faithful unordered label pairs per sample and bin
    (fidelity.top_pair_masses), with their masses ``pair_masses`` float32 [N, B, P]."""
    pair_masses: np.ndarray | None = record_field(
        "state", axes=("N", "B", "P"), dtype="float32", units="probability", default=None, kw_only=True
    )
    held_out: tuple | None = record_field("state", axes=(), dtype="tuple | None", units="1", default=None,
                                          kw_only=True)
    """(first, second int16[N, L_s] states of the leave-one-site-out carrier pair, -1 none; route int8[N, L_s];
    mass float32[N, L_s]) of every sample and selected site (painting.held_out), or None."""

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


def _raw_batches(states, bins, likelihoods, observed, sites, config, size, emission_builder, robustness_epsilon, site_correlation, skip=()):
    """Yield emissions, eligibility and observed masks for the requested contiguous sample batches."""
    if emission_builder is None:
        raise InputError(
            "painting emissions need the cohort law: pass emission_builder=functools.partial(tempered_emissions, cohort=...)"
        )
    alt_probability = states.alt_probability()
    n_samples = likelihoods.shape[0]

    def batches():
        for start in range(0, n_samples, size):
            if start in skip:
                continue
            stop = min(start + size, n_samples)
            raw, batch_observed, informative = emission_builder(
                likelihoods,
                observed,
                sites,
                slice(start, stop),
                alt_probability,
                states.background_frequency,
                bins.starts,
                bins.stops,
                config,
                robustness_epsilon=robustness_epsilon,
                site_correlation=site_correlation,
                window_index=bins.window_index,
            )
            eligible = np.any(informative, axis=1)
            yield raw, eligible, start, stop, informative, batch_observed

    return batches


def robustness_choice(likelihoods: tuple[tuple[float, float], ...]) -> float:
    """Contig maximum of the final recorded component likelihood sum; exact ties prefer smaller epsilon."""
    return min(likelihoods, key=lambda item: (-item[1], item[0]))[0]


def error_capable(states: PaintingStates) -> np.ndarray:
    """int64[S]: 1 for the labels with a panel-error state (anchored classes), 0 for the others and BACKGROUND."""
    return np.concatenate((np.asarray(states.anchored, dtype=np.int64), np.zeros(1, dtype=np.int64)))


def component_model(
    panel: ComponentPanel,
    likelihoods: ArraySource,
    observed: ArraySource,
    evidence_sites: np.ndarray,
    config: PaintingParameters,
    genetic_map: ChromosomeGeneticMap,
    *,
    robustness_epsilon: float,
    site_correlation: float,
    batch_samples: int = 1,
    cache_emissions: bool = True,
    emission_builder: EmissionBuilder | None = None,
    final_likelihood: bool = False,
    fit_workspace_bytes: int = READ_STATE_BATCH_BYTES,
    emission_sink: Callable | None = None,
    copy_mass: float,
) -> fidelity.ChainModel | None:
    """The component's copying model (rho, a, b; painting.fidelity.estimate_chain), estimated from all its samples on
    the assembled panel, or None without bins. Label continuity then uses it unchanged: a relabelling renames states
    but leaves their emissions and error capabilities.

    The tempered emissions do not depend on (rho, a, b), so every EM update reads the same batches. When the stage requests cached
    packed upper triangles they are built once and unpacked for each update (the same
    values: the ordered-pair emissions are symmetric), otherwise rebuilt for each update. The cache is released
    before label continuity unless ``emission_sink`` retains the read-state batches for decoding.
    ``fit_workspace_bytes`` limits the forward history when coalescing compiled actions."""
    n_samples = likelihoods.shape[0]
    states = build_states(panel.positions, panel.inference, panel.kept, panel.cohort_alt)
    bins = build_bins(states.positions, genetic_map, config)
    if bins.n_bins == 0:
        return None
    sites = evidence_sites[states.site_indices]
    size = max(1, min(n_samples, int(batch_samples)))
    batches = _raw_batches(states, bins, likelihoods, observed, sites, config, size, emission_builder, robustness_epsilon, site_correlation)
    n_states = states.n_states
    n_packed = n_states * (n_states + 1) // 2
    if cache_emissions:
        packed = None
        spans = []
        held = {}
        fit_buffer = None
        combined_samples = 0
        n_tracks = n_states + int(np.count_nonzero(states.anchored))
        for raw, eligible, start, stop, informative, flags in batches():
            if hasattr(raw, "path_only"):
                width = raw.matrix_width
                if (
                    width and size < n_samples
                    and (fit_buffer is None or fit_buffer.matrix_width == width)
                    and n_samples * bins.n_bins * n_tracks ** 2 * (width + 1) * 8 <= fit_workspace_bytes
                ):
                    if fit_buffer is None:
                        fit_buffer = raw.fit_buffer(n_samples)
                    held[start] = fit_buffer.copy_fit_slice(raw, start, stop)
                    combined_samples += stop - start
                else:
                    held[start] = raw.path_only()
                if emission_sink is not None:
                    emission_sink((held[start], eligible, start, stop, informative, flags))
            else:
                if packed is None:
                    packed = np.empty((n_samples, n_packed, bins.n_bins))
                emissions.pack_emissions(raw, packed, start, n_states)
            spans.append((eligible, start, stop))
            del raw

        combined_eligible = (
            np.concatenate([eligible for eligible, _, _ in spans]) if combined_samples == n_samples else None
        )
        def source():
            if combined_eligible is not None:
                yield fit_buffer, combined_eligible
            else:
                for eligible, start, stop in spans:
                    if start in held:
                        yield held[start], eligible
                    else:
                        yield emissions.unpack_emissions(packed[start:stop], n_states), eligible

    else:

        def source():
            return ((raw, eligible) for raw, eligible, *_ in batches())

    return fidelity.estimate_chain(
        source,
        error_capable(states),
        edge_morgans(bins.centers, genetic_map),
        config, site_correlation=site_correlation, final_likelihood=final_likelihood,
        edge_bp=np.diff(np.asarray(bins.centers, dtype=np.float64)),
        mass=copy_mass,  # BACKGROUND's destination mass: the contig's estimate of the unexplained copy's mass
    )


def release_component(
    panel: ComponentPanel,
    decoding: ComponentDecoding,
    config: PaintingParameters,
    *,
    census_sink: Callable[[ties.TieCensus], None] | None = None,
) -> ComponentPainting:
    """Apply the release rule once and build the component's product."""
    states = decoding.states
    if ties.census_enabled(census_sink) and decoding.bins.n_bins:
        # Continuous release thresholds are not banded. Posteriors within 1e-5 of tau enter the valley census
        # so a crossing is reported with its distance.
        tau = config.minimum_release_posterior
        first = int(panel.positions[0])
        for name, values in (("painting.release.qf", decoding.qf), ("painting.release.qaf", decoding.qaf)):
            for sample, bin_index in zip(*np.nonzero(np.abs(values - tau) < 1e-5), strict=True):
                ties.census(
                    name,
                    f"p{first}/s{int(sample)}/b{int(bin_index)}",
                    [float(values[sample, bin_index]) - tau],
                    sink=census_sink,
                )
    # The release gate is the faithful-copy mass: the pair's rows carry the sample's alleles here.
    labels, classes, status = release_tracks(
        states,
        decoding.paths,
        decoding.eligible,
        decoding.qf,
        decoding.qaf,
        decoding.local_keys,
        decoding.support,
        config.minimum_release_posterior,
        masks=decoding.masks,
    )
    # A released interval track of a bin below the stage-1 threshold was released at stage 2 (local keys).
    member_ids, member_sets = track_members(
        status,
        classes,
        decoding.local_keys,
        states.classes,
        masks=decoding.masks,
        stage_two=decoding.qf < config.minimum_release_posterior,
        anchored=states.anchored,
    )
    # The published calls: the same rule at the shared release posterior (user-facing outputs and the founder
    # release read them through ComponentPainting.published_view; the evidence release above feeds later stages).
    published_status, published_member_ids, member_sets = _published_release(states, decoding, member_sets)
    switch_counts = decoding.switch_counts.copy()
    switch_counts[~decoding.eligible] = 0
    held_cells = held_rows = held_routes = None
    if decoding.held_out is not None:
        held_cells, held_rows, held_routes = _held_out_overrides(states, decoding, labels)
    # The decoded pair path (family phase's guarded tie boundaries); ineligible samples have none (-1).
    paths = np.asarray(decoding.paths).astype(np.int8)
    paths[~decoding.eligible] = -1
    label_error = None
    if decoding.label_error is not None:
        # released bins only (ADVICE2 11.1): u where both tracks are released, v_t where track t is
        released = classes >= 0
        label_error = np.array(decoding.label_error, dtype=np.float32, copy=True)
        label_error[..., 0][~(released[:, 0, :] & released[:, 1, :])] = np.nan
        label_error[..., 1][~released[:, 0, :]] = np.nan
        label_error[..., 2][~released[:, 1, :]] = np.nan
    return ComponentPainting(
        panel=panel,
        states=states,
        bins=decoding.bins,
        transitions=decoding.transitions,
        local_keys=decoding.local_keys,
        eligible=decoding.eligible,
        labels=labels,
        classes=classes,
        status=status,
        direct=decoding.support & (classes >= 0),
        member_ids=member_ids,
        member_sets=member_sets,
        switch_counts=switch_counts,
        published_status=published_status,
        published_member_ids=published_member_ids,
        packed_emissions=decoding.packed_emissions,
        label_error=label_error,
        genotype_laws=decoding.genotype_laws,
        paths=paths,
        pair_states=decoding.pair_states,
        pair_masses=decoding.pair_masses,
        held_out_cells=held_cells,
        held_out_rows=held_rows,
        held_out_routes=held_routes,
    )


def _published_release(states, decoding, member_sets):
    """(status uint8[N, 2, B], member_ids int32[N, 2, B], member_sets): the release rule (release_tracks,
    track_members) at the shared release posterior RELEASE_POSTERIOR. Its member sets are appended to the evidence
    release's ``member_sets`` (whose ids are unchanged); a released published track is a released evidence track
    with the same decoded state, so its labels and classes follow from ``status``, the evidence release and the
    decoded path (ComponentPainting.published_view; minimum_release_posterior <= RELEASE_POSTERIOR is a setting check).
    Equal to the evidence status where the two levels agree."""
    _, classes, published = release_tracks(
        states, decoding.paths, decoding.eligible, decoding.qf, decoding.qaf, decoding.local_keys, decoding.support,
        RELEASE_POSTERIOR, masks=decoding.masks,
    )
    ids, sets = track_members(
        published, classes, decoding.local_keys, states.classes, masks=decoding.masks,
        stage_two=decoding.qf < RELEASE_POSTERIOR, anchored=states.anchored,
    )
    merged = list(member_sets)
    index = {rows: position for position, rows in enumerate(merged)}
    remap = np.empty(len(sets), dtype=np.int32)
    for position, rows in enumerate(sets):
        if rows not in index:
            index[rows] = len(merged)
            merged.append(rows)
        remap[position] = index[rows]
    return published.astype(np.uint8), remap[ids], tuple(merged)


def _held_out_overrides(states, decoding, labels):
    """(cells int32[K, 2], rows int16[K, 2], routes int64[3]): the cells (sample, selected-site index) whose held-out
    carrier (decoding.held_out, states) differs from the released labels at the site's bin (labels int32[N, 2, B],
    founder rows), with the carrier's rows; and the eligible samples' cells by route."""
    first, second, route, _ = decoding.held_out
    row_of = np.asarray([members[0] if len(members) == 1 and states.anchored[index] else -1
                         for index, members in enumerate(states.classes)] + [-1], dtype=np.int64)
    site_bin = np.repeat(np.arange(decoding.bins.n_bins, dtype=np.int64), decoding.bins.stops - decoding.bins.starts)
    first = np.asarray(first, dtype=np.int64)
    second = np.asarray(second, dtype=np.int64)
    held = np.stack((np.where(first >= 0, row_of[np.maximum(first, 0)], -1),
                     np.where(second >= 0, row_of[np.maximum(second, 0)], -1)), axis=1)      # [N, 2, L_s]
    released = np.asarray(labels)[:, :, site_bin].astype(np.int64)
    released = np.where((released >= 0).all(axis=1, keepdims=True), released, -1)
    differs = np.any(np.sort(held, axis=1) != np.sort(released, axis=1), axis=1)            # [N, L_s]
    samples, sites = np.nonzero(differs)
    cells = np.stack((samples, sites), axis=1).astype(np.int32)
    rows = held[samples, :, sites].astype(np.int16)
    eligible = np.asarray(decoding.eligible, dtype=bool)
    routes = np.bincount(np.asarray(route)[eligible].ravel().astype(np.int64), minlength=3)[:3].astype(np.int64)
    return cells, rows, routes


def decoding_grid(panel, config, genetic_map, *, reference_only: bool | None = None):
    """Construct the component's state and bin axes before decoding."""
    states = build_states(panel.positions, panel.inference, panel.kept, panel.cohort_alt)
    bins = build_bins(states.positions, genetic_map, config, reference_only=reference_only)
    if states.n_states > MAXIMUM_MASK_STATES:
        raise InvariantError(f"painting interval masks require S <= {MAXIMUM_MASK_STATES}; got {states.n_states}")
    return states, bins


def decoding_model(states, bins, evidence_sites, genetic_map, model):
    """Prepare the fixed copying transitions, local labels and sample-independent inputs."""
    n_states = states.n_states
    capable = error_capable(states)
    transitions = copying_transitions(
        edge_morgans(bins.centers, genetic_map),
        n_states,
        model.rate,
        mass=model.mass,
        error_share=model.share,
        error_rate=model.error_rate,
        site_correlation=model.site_correlation,
    )
    local_keys = local_allele_keys(states.named_alleles, bins)
    public_ids = states.public_state_ids()
    sites = evidence_sites[states.site_indices]

    return capable, transitions, local_keys, public_ids, sites


def read_decoder_for(raw):
    """painting.read_decode for a batch carrying the read state, else painting.fidelity."""
    if hasattr(raw, "path_only"):
        from . import read_decode
        return read_decode
    return fidelity


def named_states(states: PaintingStates) -> np.ndarray:
    """bool[S]: the singleton anchored classes (each names one founder row, painting.release), BACKGROUND last (no)."""
    anchored = states.anchored
    return np.asarray([len(members) == 1 and bool(anchored[index]) for index, members in enumerate(states.classes)]
                      + [False], dtype=np.bool_)


def decode_batch(raw, batch_eligible, batch_observed, informative, states, bins, model, capable,
                 local_keys, public_ids, config, *, reverse, confidence=None, errors=False, label=None, genotypes=None,
                 held_out=False, genotype_rows=None):
    """Compute one batch's candidate paths, release masses and direct support.

    ``raw`` and ``model``: emissions and copying model at the path strength (they decode). ``confidence``: None when
    the run's two strengths are equal, else (confidence model, emissions at the confidence strength): the release
    masses are then the confidence chain's posteriors of the decoded labels. With ``errors`` the label-error statistic
    (u, v) of the decoded labels is returned last: from ``label`` = (label-error model, emissions at the label-error
    strength, parameters.LABEL_ERROR_CORRELATION) when that strength differs from the release chain's (a second
    forward-backward pass; the release masses stay the release chain's), else from the release pass itself
    (fidelity.release_posteriors). The release chain's PAIR_MASS_TOP largest faithful pair masses (states, masses)
    follow the direct support. ``held_out``: also the leave-one-site-out carriers of every sample and selected site
    from the release pass (painting.held_out: first, second, route, mass), returned last; on the genotype-likelihood
    route ``genotype_rows`` = (mixed genotype likelihoods float64[n, L_s, 3], observed bool[n, L_s]) of the batch at
    the selected sites (decode_component)."""
    # Combine switch intervals from both traceback conventions, canonical track order and faithful-copy
    # release masses of the chain's Viterbi labels.
    if hasattr(raw, "path_only"):                  # read state carried (painting.read_decode)
        from . import read_decode as decoder
    else:
        decoder = fidelity
    batch_paths, batch_masks, batch_switches, other_paths = decoder.decode_candidates(
        raw,
        model,
        capable,
        local_keys,
        states.named_alleles,
        batch_observed,
        bins.starts,
        bins.stops,
        states.n_classes,
        reverse=reverse,
        tie=config.viterbi_tie,
    )
    chain_raw, chain_model = (raw, model) if confidence is None else (confidence[1], confidence[0])
    own_errors = errors and label is None
    request = None
    if held_out:
        # held_out == "complete" (checks only): exact cells process every track pair (painting.held_out)
        request = (named_states(states), float(config.minimum_release_posterior), float(config.emission_log_floor),
                   held_out == "complete")
        if not hasattr(chain_raw, "path_only"):
            from .read_inputs import design_weights

            mixed, seen = genotype_rows
            weight = design_weights(informative, bins.starts, float(chain_model.site_correlation), bins.window_index)
            alt = np.vstack((states.alt_probability(), states.background_frequency[None, :]))
            request = request + ((alt, mixed, weight, np.asarray(seen, dtype=bool) & np.asarray(informative, dtype=bool),
                                  np.asarray(bins.starts, dtype=np.int64), np.asarray(bins.stops, dtype=np.int64)),)
    released = (read_decoder_for(chain_raw)).release_posteriors(
        chain_raw, chain_model, capable, batch_paths, other_paths, public_ids, local_keys,
        errors=own_errors, genotypes=genotypes, pairs=PAIR_MASS_TOP, held_out=request,
    )
    found = None
    if held_out:
        found, released = released[-1], released[:-1]
    batch_qf, batch_qaf = released[:2]
    pair_index = 4 if own_errors else 2
    batch_pairs = released[pair_index : pair_index + 2]
    laws = () if genotypes is None else (released[-1],)
    if errors and label is not None:
        released = (batch_qf, batch_qaf) + tuple((read_decoder_for(label[1])).release_posteriors(
            label[1], label[0], capable, batch_paths, other_paths, public_ids, local_keys, errors=True
        )[2:])
    del raw
    batch_support = hmm.direct_support(
        batch_paths, states.named_alleles, informative, bins.starts, bins.stops, states.n_classes
    )
    batch_support[~batch_eligible] = False
    extra = () if found is None else (found,)
    if errors:
        return (batch_paths, batch_masks, batch_switches, batch_qf, batch_qaf, batch_support, *batch_pairs,
                released[2], released[3], *laws, *extra)
    return (batch_paths, batch_masks, batch_switches, batch_qf, batch_qaf, batch_support, *batch_pairs, *laws,
            *extra)
