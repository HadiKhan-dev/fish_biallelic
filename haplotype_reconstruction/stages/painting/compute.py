"""Orchestrate painting progress, sample blocks and component cache residency."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import fcntl
from functools import partial
import json
import os
import threading
from typing import Any, Protocol
import uuid

import numpy as np

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.likelihoods import LikelihoodView
from ...contracts.painting import ComponentPainting, LabelContinuity, Painting
from ...contracts.panels import ComponentPanel, relabel_rows
from ...contracts.payload import from_payload, to_payload
from ...core import ties
from ...core.errors import InvariantError
from ...engine.cpu import claim_threads, thread_budget
from ...engine.memory import MEMORY_SOFT_FRACTION, current_governor, process_alive, process_start_ticks
from ...engine.runtime import affinity_cpus, current_settings, memory_pressure
from ...science.painting import emissions, fidelity
from ...science.painting.emissions import ArraySource, EmissionBuilder
from ...science.painting.label_continuity import blend_chain_model, relabel_component
from ...science.painting.parameters import (
    AMPLITUDE_CACHE_BYTES, EMISSION_CACHE_MAX_BYTES, LABEL_ERROR_CORRELATION, NOMINAL_WINDOW_SITES,
    PAIR_MASS_TOP, PILOT_CACHE_BYTES,
    READ_STATE_BATCH_BYTES, READ_STATE_CACHE_BYTES, READ_TABLE_CACHE_BYTES, PaintingParameters,
)
from ...science.painting.projected import ProjectedBuilder, cache_row_bytes
from ...science.painting.read_inputs import ReadEmissionBuilder
from ...science.painting.run import (ComponentDecoding, PaintingEvidence, _raw_batches,
                                      component_model, decoding_grid, decoding_model, decode_batch, release_component)
from ...science.painting.states import PaintingStates, build_states, build_bins, with_cohort
from ...science.shared.observation import coded_source
from ...science.painting.transitions import PaintingTransitions, destination_law

class PaintingProgress(Protocol):
    """Checkpoint records of one painting derivation (the stage binds them to the store): ``load`` returns a saved
    payload or None, ``save`` publishes one atomically. Keys are relative to the painting."""

    def load(self, key: str) -> Any | None: ...

    def save(self, key: str, payload: Any) -> None: ...


# Sample blocks are fixed across CPU-sized batches so another node can reuse every complete block.
PROGRESS_BLOCK_SAMPLES = 16


def _packed_bytes(panel, samples, config, genetic_map):
    states, bins = decoding_grid(panel, config, genetic_map)
    return 8 * samples * (states.n_states * (states.n_states + 1) // 2) * bins.n_bins


def _read_state(builder: Any) -> tuple[Any, np.ndarray | None]:
    """(the read-state builder behind ``builder`` (science.painting.read_inputs.ReadEmissionBuilder; None for the
    emissions without read state), the ``columns`` keyword bound around it)."""
    columns = None
    while isinstance(builder, partial):
        columns = builder.keywords.get("columns", columns)
        builder = builder.func
    return (builder if hasattr(builder, "sample_bytes") else None), columns


def _decoder_bytes(states: PaintingStates, n_bins: int) -> int:
    """Per-sample working bytes of the scalar chain's estimation and decoding."""
    n_track = states.n_states + int(np.sum(states.anchored))
    return max(
        1, 40 * n_track * n_track * n_bins + 16 * states.n_states * states.n_states * n_bins + 24 * states.n_sites
    )


def _read_decoder_bytes(states: PaintingStates, n_bins: int) -> int:
    """Per-sample working bytes alongside the read-state chain (structured emissions, posteriors, site masks).

    The read-state chain's own checkpointed forward / uint16-backpointer Viterbi working set is accounted in
    ``ReadEmissionBuilder.sample_bytes`` via ``read_chain.working_set_bytes`` so it is not double-counted with
    the scalar chain's dense tables.
    """
    n_track = states.n_states + int(np.sum(states.anchored))
    return max(
        1, 8 * n_track * n_track * n_bins + 24 * states.n_states * states.n_states * n_bins + 24 * states.n_sites
    )


def _read_shared_bytes(states: PaintingStates, n_bins: int) -> int:
    """Shared per-batch table bytes of the read-state chain (compact rank-1+diagonal edge transition vectors)."""
    n_track = states.n_states + int(np.sum(states.anchored))
    return 32 * max(0, n_bins - 1) * n_track


_HEADROOM_LOCK = threading.Lock()
_LOCAL_RESERVATIONS: dict[str, dict[str, int]] = {}
try:
    _PAGE_SIZE = int(os.sysconf("SC_PAGE_SIZE"))
except (AttributeError, ValueError, OSError):
    _PAGE_SIZE = 4096


def _process_rss_bytes(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/statm", encoding="ascii") as handle:
            parts = handle.read().split()
            return int(parts[1]) * _PAGE_SIZE if len(parts) > 1 else 0
    except (OSError, ValueError, IndexError):
        return 0


def _headroom_ledger_path() -> str | None:
    governor = current_governor()
    handle = getattr(governor, "handle", None) if governor is not None else None
    return f"{handle}.read_headroom" if handle else None


@contextmanager
def _locked_headroom_state():
    """Serialize read-headroom planning and reservation across threads and worker processes."""
    with _HEADROOM_LOCK:
        path = _headroom_ledger_path()
        if path is None:
            entries = dict(_LOCAL_RESERVATIONS)

            def commit_local(updated: dict[str, dict[str, int]]) -> None:
                _LOCAL_RESERVATIONS.clear()
                _LOCAL_RESERVATIONS.update(updated)

            yield entries, commit_local
            return
        fd = None
        locked = False
        try:
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
            os.lseek(fd, 0, os.SEEK_SET)
            chunks = []
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
            raw = b"".join(chunks)
            try:
                loaded = json.loads(raw.decode("utf-8")) if raw else {}
                entries = loaded if isinstance(loaded, dict) else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                entries = {}
        except OSError:
            if fd is not None:
                try:
                    if locked:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                finally:
                    os.close(fd)
            entries = dict(_LOCAL_RESERVATIONS)

            def commit_fallback(updated: dict[str, dict[str, int]]) -> None:
                _LOCAL_RESERVATIONS.clear()
                _LOCAL_RESERVATIONS.update(updated)

            yield entries, commit_fallback
            return
        except BaseException:
            if fd is not None:
                try:
                    if locked:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                finally:
                    os.close(fd)
            raise
        try:
            def commit_file(updated: dict[str, dict[str, int]]) -> None:
                payload = json.dumps(updated, separators=(",", ":")).encode("utf-8")
                os.lseek(fd, 0, os.SEEK_SET)
                os.ftruncate(fd, 0)
                view = memoryview(payload)
                while view:
                    written = os.write(fd, view)
                    if written <= 0:
                        raise OSError("short write to read-headroom ledger")
                    view = view[written:]

            yield entries, commit_file
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _prune_and_summarize(
    entries: dict[str, dict[str, int]], exclude_token: str | None = None
) -> tuple[dict[str, dict[str, int]], int, int, int, bool]:
    """Prune exited PIDs and summarize other active tasks' unmaterialized bytes, total bytes and CPU shares."""
    live: dict[str, dict[str, int]] = {}
    pruned = False
    by_pid: dict[int, list[dict[str, int]]] = {}
    other_cores = 0
    for token, info in entries.items():
        if not isinstance(info, dict):
            pruned = True
            continue
        pid = int(info.get("pid", 0))
        started = int(info.get("started", 0))
        if pid <= 0 or not process_alive(pid, started):
            pruned = True
            continue
        live[token] = info
        if token == exclude_token:
            continue
        by_pid.setdefault(pid, []).append(info)
        other_cores += max(0, int(info.get("cores", 0)))
    pending = 0
    reserved_total = 0
    for pid, group in by_pid.items():
        reserved = sum(max(0, int(item.get("bytes", 0))) for item in group)
        reserved_total += reserved
        baseline = min(max(0, int(item.get("rss", 0))) for item in group)
        current_rss = _process_rss_bytes(pid)
        materialized = max(0, current_rss - baseline) if current_rss > 0 and baseline > 0 else 0
        pending += max(0, reserved - materialized)
    return live, pending, reserved_total, other_cores, pruned


def _compute_headroom(requested: int, pending: int, reserved_total: int, other_cores: int) -> tuple[int, int]:
    """Return (available_headroom_bytes, granted_cores) after accounting for concurrent reservations."""
    pressure = memory_pressure()
    governor = current_governor()
    budget = thread_budget()
    affinity = max(1, int(affinity_cpus()))
    # A23-B2 / A36-10: inside a configured run, divide headroom by configured cores (not full host affinity).
    settings = current_settings()
    if settings is not None and getattr(settings, "cores", None):
        affinity = min(affinity, max(1, int(settings.cores)))
    granted = requested if budget is None else budget.threads()
    my_cores = max(1, min(int(granted), affinity))
    if pressure is None:
        if governor is None:
            # A23-B2: reserve room for both the read-state/table caches and the active batch workspace
            # so pressure-less environments never collapse headroom to 0 when parts >= READ_STATE_CACHE_BYTES.
            fallback = READ_STATE_CACHE_BYTES + READ_STATE_BATCH_BYTES + READ_TABLE_CACHE_BYTES
            return max(0, fallback - reserved_total), my_cores
        used, limit = governor.pressure_sample()
        available = limit - used
    else:
        used, limit, available = pressure
        if governor is not None:
            limit = min(limit, governor.limit)
        # The governor's effective use (MemoryGovernor._sample_pressure): memory_pressure reports no working set
        # without a memory cgroup, where what the host lacks against the limit is the use to keep the reserve from.
        used = max(used, limit - available)
    raw_headroom = min(available, int(MEMORY_SOFT_FRACTION * limit) - used)
    net_headroom = max(0, raw_headroom - pending)
    denom = max(my_cores, affinity - other_cores)
    return max(0, net_headroom * my_cores // denom), my_cores


def _read_headroom(requested: int, *, exclude: str | None = None) -> int:
    """The part of live job headroom available to this task's current CPU share, net of concurrent reservations."""
    with _locked_headroom_state() as (entries, commit):
        live, pending, reserved_total, other_cores, pruned = _prune_and_summarize(entries, exclude_token=exclude)
        if pruned:
            commit(live)
        headroom, _ = _compute_headroom(requested, pending, reserved_total, other_cores)
        return headroom


class _HeadroomLease:
    """Active read-state memory reservation released when a component finishes."""

    def __init__(self) -> None:
        self.token = uuid.uuid4().hex
        self.active = False

    def release(self) -> None:
        if not self.active:
            return
        try:
            with _locked_headroom_state() as (entries, commit):
                live, _, _, _, pruned = _prune_and_summarize(entries)
                removed = live.pop(self.token, None) is not None
                if removed or pruned:
                    commit(live)
        except OSError:
            pass
        finally:
            self.active = False


def _size_projected_batches(builder, selected, states, bins, samples, requested, extra_strengths, budget,
                            raw_headroom, *, apply_limits):
    """Budget the pilot, dense scalar decode and optional caches within the current task grant.

    The packed EM triangle, continuity screen and release triangle live at different times. One common
    ceiling suffices. The pilot cache lives across all three. Transient depth tables and the retained
    read parts share a single builder across the chromosome.
    """
    labels, count = states.n_states, bins.n_bins
    reads = builder.reads
    stats = reads.cache_statistics()
    own = 2 * reads.minor + 3
    per_sample = builder.sample_bytes(selected, labels, count, extra_strengths) + _decoder_bytes(states, count)
    # Genotype laws, decoded tracks, pair probabilities, release arrays and masks are sample-wide.
    fixed = samples * (8 * len(selected) + (64 + 6 * PAIR_MASS_TOP) * count)
    # One shared int64 allele code per label and site, plus a mismatch flag per site.
    fixed += len(selected) * (8 * labels + 1)
    usable = max(0, raw_headroom - fixed)
    triangle = 8 * samples * (labels * (labels + 1) // 2) * count
    fits = triangle + per_sample <= usable
    retained = triangle if fits else 0
    # When the packed triangle does not fit, reserve enough headroom for the depth table and pilot
    # cache before widening the sample batch; otherwise a wide batch can starve table_cache_bytes
    # to zero and rebuild read operators on every EM iteration (F211).
    full = samples * cache_row_bytes(len(selected), labels, count)
    pilot = min(PILOT_CACHE_BYTES, full)
    pilot_need = max(0, pilot - builder.used_bytes)
    if fits:
        width = max(1, min(samples, requested, (usable - retained) // per_sample))
    else:
        cache_reserve = min(
            max(0, usable - per_sample),
            pilot_need + min(READ_TABLE_CACHE_BYTES, max(0, usable - per_sample) // 16),
        )
        width = max(1, min(samples, requested, max(per_sample, usable - cache_reserve) // per_sample))
    work = fixed + width * per_sample + retained
    available = max(0, raw_headroom - work)
    # Under tight headroom without a retained triangle, prioritize packed pilot scores (to avoid rebuilding
    # the coherent read pilot on every EM iteration) while keeping a lean depth-table share so DepthCache
    # never thrashes (F211).
    if fits:
        scores = min(available, pilot_need)
        available -= scores
        # A resident table reserves virtual slots. Most class pages may still be untouched and
        # absent from RSS, so a renewed lease must cover all pages that the next batch can touch.
        table = min(available, READ_TABLE_CACHE_BYTES)
        available -= table
    else:
        table_floor = min(READ_TABLE_CACHE_BYTES, available // 16)
        scores = min(max(0, available - table_floor), pilot_need)
        available -= scores
        table = min(available, READ_TABLE_CACHE_BYTES)
        available -= table
    amplitudes = min(available, AMPLITUDE_CACHE_BYTES, samples * (8 * labels * labels * count + 9))
    available -= amplitudes
    tiling = 8 * samples * len(selected) * (own * own + 5 * own + 1)
    # Once every sample's score fits, a fixed reference panel never reopens the
    # much larger read tables for these sites. Trial exchanges can still need them.
    if builder.fixed_panel and builder.used_bytes + scores >= full:
        parts = 0
    else:
        parts = min(available, tiling, max(0, builder.parts_limit - stats["bytes"]))
    if apply_limits:
        reads.table_cache_bytes = table
        reads.cache_bytes = stats["bytes"] + parts
        builder.cache_bytes = builder.used_bytes + scores
        builder.amplitude_cache_bytes = amplitudes
        builder.packed_budget = min(budget, retained)
    return width, width, fits, 0, False, work + scores + table + amplitudes + parts


def _size_read_batches(builder, selected, states, bins, samples, requested, extra_strengths, budget, raw_headroom,
                       *, apply_limits=False):
    """Size batches from a headroom snapshot and return (fit_batch, decode_batch, fits, coalesce, reuse, planned)."""
    labels, count = states.n_states, bins.n_bins
    if isinstance(builder, ProjectedBuilder):
        return _size_projected_batches(builder, selected, states, bins, samples, requested, extra_strengths,
                                       budget, raw_headroom, apply_limits=apply_limits)
    maximum = max(1, min(samples, requested))
    own = 2 * builder.minor + 3
    stats = builder.cache_statistics()
    cache_free = max(0, builder.cache_bytes - int(stats["bytes"]))
    table_growth = max(0, READ_TABLE_CACHE_BYTES - int(stats.get("table_bytes", 0)))
    # A23-B2: one tiling of label-independent parts (composed + laws + class_lik + cond_loss);
    # a second tiling is only added if fit and decode use different batch sizes without reuse.
    one_tiling = 8 * samples * len(selected) * (own * own + 5 * own + 1)
    shared_bytes = _read_shared_bytes(states, count)
    fit_bytes = builder.fit_bytes(selected, labels, count)
    masks = 2 * len(selected)
    chain_bytes = _read_decoder_bytes(states, count)
    scalar = 8 * labels * labels * count
    build_bytes = builder.sample_bytes(selected, labels, count, 0, search=False) + scalar + masks + chain_bytes
    decode_bytes = builder.sample_bytes(selected, labels, count, extra_strengths) + scalar + masks + chain_bytes
    retained = samples * (fit_bytes + masks)
    fit_work = max(build_bytes, fit_bytes + chain_bytes)
    decode_work = max(decode_bytes, (1 + extra_strengths) * fit_bytes + chain_bytes)
    # A23-B1: charge the component's actual packed-emission bytes (0 if > budget), not the full 8 GiB contig budget.
    packed_bytes = 8 * samples * (labels * (labels + 1) // 2) * count
    packed_keep = packed_bytes if packed_bytes <= budget else 0

    def _evaluate(parts_bytes: int):
        usable = max(0, raw_headroom - shared_bytes)
        cache_growth = min(min(parts_bytes, cache_free) + table_growth, max(0, usable - packed_keep - decode_work))
        headroom = max(0, usable - cache_growth)
        # Prioritize retaining compact compiled fit emissions (fits=True) over reserving the full optional
        # parts cache: dropping fits rebuilds the coherent read operator on every EM iteration (4-5x CPU).
        full = samples <= maximum and samples * fit_work <= headroom
        fits = full or retained + fit_work <= headroom
        if not fits and retained + fit_work <= usable:
            target_batch = min(maximum, max(1, (usable - retained) // fit_work))
            cache_growth = min(cache_growth, max(0, usable - retained - target_batch * fit_work))
            headroom = max(0, usable - cache_growth)
            full = samples <= maximum and samples * fit_work <= headroom
            fits = full or retained + fit_work <= headroom
        work = headroom if full or not fits else headroom - retained
        fit_batch = max(1, min(maximum, work // fit_work))
        decode_batch = max(1, min(maximum, (headroom - packed_keep) // decode_work))
        # Reserve a build even when the fitted actions survive, since a resume or relabel can miss them.
        reuse = fits and (1 + extra_strengths) * retained + fit_batch * decode_work + packed_keep <= headroom
        if reuse:
            decode_batch = fit_batch
        # The fit coalesces its batches into one array within this workspace.
        coalesce = max(0, work - retained)
        fit_peak = samples * fit_work if full else ((retained if fits else 0) + fit_batch * fit_work)
        decode_peak = packed_keep + ((1 + extra_strengths) * retained if reuse else 0) + decode_batch * decode_work
        planned = int(cache_growth + shared_bytes + max(fit_peak, decode_peak))
        return (fit_batch, decode_batch, fits, coalesce, reuse, planned), cache_growth

    plan, growth = _evaluate(one_tiling)
    if not plan[4] and plan[0] != plan[1] and samples > maximum:
        plan, growth = _evaluate(2 * one_tiling)
    if apply_limits:
        # Optional admission follows the same byte split as the lease. Existing cache entries
        # are resident already and are excluded from the incremental headroom estimate.
        tables = min(growth, table_growth)
        builder.table_cache_bytes = int(stats.get("table_bytes", 0)) + tables
        builder.cache_bytes = min(builder.cache_bytes, int(stats["bytes"]) + growth - tables)
    return plan


def _read_batches_with_cores(
    builder, selected, states, bins, samples, requested, extra_strengths, budget, *,
    lease: _HeadroomLease | None = None, follow_task: bool = False,
):
    """Atomically read headroom, size batches, record lease, and return (..., granted_cores)."""
    with _locked_headroom_state() as (entries, commit):
        exclude = None if lease is None else lease.token
        live, pending, reserved_total, other_cores, pruned = _prune_and_summarize(entries, exclude_token=exclude)
        raw_headroom, my_cores = _compute_headroom(requested, pending, reserved_total, other_cores)
        # A task's dispatch width can be stale by the time its panel is ready.
        # Use exactly the grant that sized this lease, including a smaller grant.
        width = my_cores if follow_task and thread_budget() is not None else requested
        fit_batch, decode_batch, fits, coalesce, reuse, planned = _size_read_batches(
            builder, selected, states, bins, samples, width, extra_strengths, budget, raw_headroom,
            apply_limits=lease is not None,
        )
        if lease is not None:
            pid = os.getpid()
            live[lease.token] = {
                "pid": pid,
                "started": int(process_start_ticks(pid) or 0),
                "bytes": int(planned),
                "rss": int(_process_rss_bytes(pid)),
                "cores": int(my_cores),
            }
            commit(live)
            lease.active = True
        elif pruned:
            commit(live)
        return fit_batch, decode_batch, fits, coalesce, reuse, my_cores


def _read_batches(builder, selected, states, bins, samples, requested, extra_strengths, budget, *,
                  lease: _HeadroomLease | None = None):
    """Atomically read headroom, size batches, and (when ``lease`` is provided) record the planned reservation."""
    return _read_batches_with_cores(
        builder, selected, states, bins, samples, requested, extra_strengths, budget, lease=lease
    )[:5]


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
    reference_only: bool = False,
    fit_emissions: dict | None = None,
    copy_mass: float,
) -> ComponentDecoding:
    """Decode every sample of one component (all samples of ``likelihoods``).

    ``copy_mass``: the contig's discovery estimate of the unexplained copy's mass
    (contracts.discovery.UnexplainedCopyEstimate), used as the initial mass for per-component MAP-EM refinement
    and as the fallback destination mass for a component without bins; a fitted ``model`` carries its
    component-refined ``model.mass``.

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
    ``label_errors``: also the label-error statistic of the decoded labels (fidelity.label_errors; opt-in diagnostic
    decode, ADVICE2 11.1), read from the chain at the label-error strength (parameters.LABEL_ERROR_CORRELATION, the
    untempered chain): from the release pass when the release chain is at that strength, else from a second pass
    over that strength's emissions (the path emissions rescaled by emissions.confidence_scale, with the read state's
    matrices at its weights) and ``label_model``, the copying model fitted at it (required when the strength differs
    from both run strengths). The labels, their release and the packed emissions do not depend on it.
    """
    n_samples = likelihoods.shape[0]
    states, bins = decoding_grid(panel, config, genetic_map)
    n_states = states.n_states
    n_bins = bins.n_bins
    if n_bins == 0:
        empty_grid = np.zeros((n_samples, 2, 0), dtype=np.int32)
        no_edges = np.zeros(0, dtype=np.float64)
        # A23-B7: record the release (confidence) site_correlation on empty components, matching nonempty ones.
        empty_corr = float(site_correlation if confidence_model is None else confidence_model.site_correlation)
        return ComponentDecoding(
            states=states,
            bins=bins,
            transitions=PaintingTransitions(
                n_states,
                no_edges,
                destination_law(n_states, copy_mass),
                site_correlation=empty_corr,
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
            pair_states=None if reference_only else np.zeros((n_samples, 0, PAIR_MASS_TOP, 2), dtype=np.uint8),
            pair_masses=None if reference_only else np.zeros((n_samples, 0, PAIR_MASS_TOP), dtype=np.float32),
        )
    if model is None:
        raise InvariantError("a nonempty painting component requires its assembled-panel model")
    capable, transitions, local_keys, public_ids, sites = decoding_model(
        states, bins, evidence_sites, genetic_map, model
    )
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
    fixed_bytes = packed_bytes if not reference_only and packed_bytes <= emission_cache_bytes else 0
    read_state, columns = _read_state(emission_builder)
    projected = isinstance(read_state, ProjectedBuilder)
    if label_scaled and read_state is not None and not projected and read_state.label_correlation is None and n_states > 1:
        # Refused here, whatever the memory budget decides about retaining fitted emissions: the per-batch check
        # below sees only rebuilt batches.
        raise InvariantError("the emission builder carries no label-error strength (stage_builder)")
    if projected:
        # Phase builds separate, corrected read evidence. A pilot triangle already includes read history
        # and cannot be reused as ordinary marker evidence. Keep triangles local to fitting and screening.
        fixed_bytes = 0
        selected = emissions.contig_columns(np.asarray(sites, dtype=np.int64), columns)
        bytes_per_sample = _decoder_bytes(states, n_bins) + read_state.sample_bytes(
            selected, n_states, n_bins, int(confidence_model is not None) + int(label_scaled),
        )
        shared_chain_bytes = 0
    elif read_state is not None:      # the batch's read matrices, label-independent parts and checkpointed chain state
        selected = emissions.contig_columns(np.asarray(evidence_sites, dtype=np.int64)[states.site_indices], columns)
        bytes_per_sample = (
            _read_decoder_bytes(states, n_bins)
            + (8 * n_states * n_states * n_bins if label_scaled else 0)
            + read_state.sample_bytes(
                selected, n_states, n_bins, int(confidence_model is not None) + int(label_scaled)
            )
        )
        shared_chain_bytes = _read_shared_bytes(states, n_bins)
    else:
        bytes_per_sample = _decoder_bytes(states, n_bins) + (8 * n_states * n_states * n_bins if label_scaled else 0)
        shared_chain_bytes = 0
    packed = np.empty((n_samples, n_packed, n_bins)) if fixed_bytes else None
    size = max(1, min(n_samples, int(batch_samples)))
    budget = fixed_bytes + shared_chain_bytes + size * bytes_per_sample

    paths = np.empty((n_samples, 2, n_bins), dtype=np.int32)
    masks = np.empty((n_samples, 2, n_bins), dtype=np.int64)
    switch_counts = np.zeros(n_samples, dtype=np.int64)
    qf = np.empty((n_samples, n_bins))
    qaf = np.empty((n_samples, n_bins))
    support = np.empty((n_samples, 2, n_bins), dtype=np.bool_)
    eligible = np.empty(n_samples, dtype=np.bool_)
    label_error = np.full((n_samples, n_bins, 3), np.nan, dtype=np.float32) if label_errors else None
    pair_states = pair_masses = laws = dosage_inputs = None
    if not reference_only:
        pair_states = np.empty((n_samples, n_bins, PAIR_MASS_TOP, 2), dtype=np.uint8)
        pair_masses = np.empty((n_samples, n_bins, PAIR_MASS_TOP), dtype=np.float32)
        laws = np.empty((n_samples, states.n_sites, 2), dtype=np.float32)
        site_bin = np.repeat(np.arange(n_bins, dtype=np.int64), bins.stops - bins.starts)
        dosage_inputs = (site_bin, np.vstack((states.alt_probability(), states.background_frequency)))
        budget += laws.nbytes + pair_states.nbytes + pair_masses.nbytes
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
            if label_error is not None and "label_error" not in saved:
                continue
            end = min(block + PROGRESS_BLOCK_SAMPLES, n_samples)
            paths[block:end], masks[block:end] = saved["paths"], saved["masks"]
            switch_counts[block:end], qf[block:end], qaf[block:end] = saved["switches"], saved["qf"], saved["qaf"]
            support[block:end], eligible[block:end] = saved["support"], saved["eligible"]
            if label_error is not None:
                label_error[block:end] = saved["label_error"]
            if not reference_only:
                pair_states[block:end], pair_masses[block:end] = saved["pair_states"], saved["pair_masses"]
                laws[block:end] = saved["genotype_laws"]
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
            claim_threads(max_threads=stop - start)
        confident = None
        scalar = raw.raw if hasattr(raw, "path_only") else raw          # the label emissions (read state: the scalar part)
        if projected and (confidence_model is not None or label_scaled):
            # The pilot's incoming histories always use path strength. Only the final divisor changes.
            # P8-04: reuse the WindowDesign already computed by ProjectedBuilder for this batch.
            reads = read_state.reads
            design = read_state.batch_design(
                start, stop, selected, bins.starts, bins.stops, bins.window_index, informative,
            )
            if design is None:
                design = emissions.window_design(
                    reads.positions[selected], informative, bins.starts, bins.stops, bins.window_index,
                    reads._sample_carry_bp(np.arange(start, stop)),
                )
            path_divisor = design.divisor(site_correlation)
        if projected and confidence_model is not None:
            confident = scalar * (path_divisor / design.divisor(release_correlation))[:, None, :]
        elif confidence_model is not None:
            held = fit_emissions.get(float(confidence_model.site_correlation))
            if held:
                if held is not path_fit:
                    # M-B17: held_batch was already built at confidence strength with exact D_eff; do not overwrite raw.
                    confident = held.pop(start)[0]
                elif hasattr(raw, "path_only") and raw.confidence_ratio is not None:
                    confident = raw.with_raw(scalar * raw.confidence_ratio[:, None, :])
                else:
                    scaled = scalar * emissions.confidence_scale(
                        informative, bins.starts, site_correlation, confidence_model.site_correlation, bins.window_index
                    )[:, None, :]
                    confident = raw.with_raw(scaled) if hasattr(raw, "path_only") else scaled
            else:
                scaled = scalar * emissions.confidence_scale(
                    informative, bins.starts, site_correlation, confidence_model.site_correlation, bins.window_index
                )[:, None, :]
                confident = raw.at_confidence(scaled) if hasattr(raw, "path_only") else scaled
        label = None
        if label_scaled:
            if projected:
                labelled = scalar * (path_divisor / design.divisor(LABEL_ERROR_CORRELATION))[:, None, :]
            elif hasattr(raw, "path_only"):
                held = fit_emissions.get(float(LABEL_ERROR_CORRELATION))
                if held:
                    if held is not path_fit:
                        labelled = held.pop(start)[0]
                    elif raw.label_ratio is not None:
                        labelled = raw.with_raw(scalar * raw.label_ratio[:, None, :])
                    else:
                        labelled = raw.with_raw(
                            scalar * emissions.confidence_scale(
                                informative, bins.starts, site_correlation, LABEL_ERROR_CORRELATION, bins.window_index
                            )[:, None, :]
                        )
                elif raw.label is None and n_states > 1 and raw.initial.shape[-1] > 1:
                    raise InvariantError("the emission builder carries no label-error strength (stage_builder)")
                else:
                    scaled_l = scalar * emissions.confidence_scale(
                        informative, bins.starts, site_correlation, LABEL_ERROR_CORRELATION, bins.window_index
                    )[:, None, :]
                    labelled = raw.at_label(scaled_l)
            else:
                labelled = scalar * emissions.confidence_scale(
                    informative, bins.starts, site_correlation, LABEL_ERROR_CORRELATION, bins.window_index
                )[:, None, :]
            label = (label_model, labelled)
        if hasattr(raw, "path_only"):
            # A36-01: release all deferred site_tape & prebuilt matrix references before decode_batch().
            for deferred in (raw.confidence, raw.label):
                if deferred is not None:
                    for attr in ("tape", "initial", "weight", "shared", "matrices", "scales"):
                        if hasattr(deferred, attr):
                            setattr(deferred, attr, None)
            raw = raw.path_only()
        if label_pass and not label_scaled:
            label = (model, raw)                    # the label-error strength is the path strength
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
        if not reference_only:
            pair_states[start:stop], pair_masses[start:stop] = decoded[6], decoded[7]
            laws[start:stop] = decoded[-1]
        if label_error is not None:
            label_error[start:stop, :, 0] = decoded[8]
            label_error[start:stop, :, 1:] = np.transpose(decoded[9], (0, 2, 1))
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
                        **({} if reference_only else dict(
                            genotype_laws=laws[block:end],
                            pair_states=pair_states[block:end],
                            pair_masses=pair_masses[block:end],
                        )),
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
        pair_states=pair_states,
        pair_masses=pair_masses,
    )


def _unwrap_likelihoods(likelihoods: Any) -> Any:
    """Unwrap nested channel/contamination LikelihoodView wrappers to the underlying coded/window source."""
    source = coded_source(likelihoods)
    while isinstance(source, LikelihoodView) and hasattr(source, "source"):
        source = coded_source(source.source)
    return source


def _component_sources(
    panel: ComponentPanel,
    likelihoods: ArraySource,
    observed: ArraySource,
    sites: np.ndarray,
    config: PaintingParameters,
    genetic_map: ChromosomeGeneticMap,
    budget: int,
    *,
    on_resident: Callable[[], int | None] | None = None,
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
    states = build_states(panel.positions, panel.inference, panel.kept, panel.cohort_alt)
    bins = build_bins(states.positions, genetic_map, config)
    if bins.n_bins == 0:
        return unchanged
    packed = 8 * likelihoods.shape[0] * (states.n_states * (states.n_states + 1) // 2) * bins.n_bins
    copy_bytes = likelihoods.resident_bytes(len(sites)) + observed.resident_bytes(len(sites))
    if copy_bytes + (packed if packed <= budget else 0) > budget:
        return unchanged
    if on_resident is not None:
        pinned = int(on_resident() or 0)
        if pinned > 0:
            budget = max(0, budget - pinned)
            # Re-measure after pinning so sources whose unpinned resident_bytes included
            # table_bytes (e.g. _CodedWindow) do not double-charge pinned tables.
            copy_bytes = likelihoods.resident_bytes(len(sites)) + observed.resident_bytes(len(sites))
    copy = likelihoods.resident_columns(sites)
    resident = (
        copy,
        # the observation copy borrows the coded copy's codes (under allele-loss/contamination views: its source)
        observed.resident_columns(sites, _unwrap_likelihoods(copy)),
        np.arange(len(sites), dtype=np.int64),
        np.asarray(sites, dtype=np.int64),
    )
    return resident, max(0, budget - copy_bytes)


def paint_chromosome(
    panels: tuple[ComponentPanel, ...],
    evidence: PaintingEvidence,
    config: PaintingParameters,
    genetic_map: ChromosomeGeneticMap,
    *,
    batch_samples: int = 1,
    follow_task: bool = False,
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
    reference_only: bool = False,
    copy_mass: float,
) -> Painting:
    """Label continuity, then the painting of every component of one chromosome.

    ``copy_mass``: the contig's discovery estimate of the unexplained copy's mass
    (contracts.discovery.UnexplainedCopyEstimate, read from discovery by the stage), used as the initial BACKGROUND
    destination mass for each component's MAP-EM copying-model refinement (and empty-component fallback); each
    fitted ``ChainModel`` carries its component-refined ``model.mass``.

    ``panels``: the final assembly's ComponentPanels in genomic order;
    ``evidence``: the contig's evidence (all samples); ``genetic_map``: the
    contig's ChromosomeGeneticMap; ``reverse``: the run's tie-convention reversal (TieSettings.reverse), required.
    ``follow_task`` lets graph tasks replace their dispatch batch with the current grant at read-state planning.
    Direct callers keep their requested batch, subject to available memory.
    Numba kernels use the caller's thread team. ``site_correlation`` is the run's path strength (model fit, label
    continuity and decoding); ``confidence_correlation`` (None = the same) is the run's confidence strength: a second
    fit of the copying model at that strength gives the release posteriors, and later stages read emissions at it.
    With read inputs, each component fits and decodes on projected conditional likelihood increments.
    The same pilot is used for both strengths and rebuilt for each proposed label exchange.
    A reference-only decode needs the evidence release for pedigree. It omits genotype and top-pair
    summaries, which are only consumed on the original fine painting. The bin grid is set by config.
    A supplied label_continuity fixes the fine painting's
    row outcome: apply it before fitting this resolution's own chain and do not search again. ``emission_builder``
    (None: resident tempered emissions under the evidence's own cohort law, ``evidence.loo_frequencies``).
    """
    if emission_builder is None:
        emission_builder = partial(emissions.tempered_emissions, cohort=evidence.loo_frequencies,
                                   allele_misread=allele_misread)
    panels = with_cohort(panels, evidence.loo_frequencies)  # BACKGROUND's law: the cohort ALT frequency
    likelihoods = evidence.likelihoods
    observed = evidence.observed
    epsilon = robustness_epsilon
    cache_remaining = max(0, int(emission_cache_bytes))
    components: list[ComponentPainting] = []
    continuity: list[LabelContinuity] = []
    # The label-error statistic's own copying model (parameters.LABEL_ERROR_CORRELATION, the untempered chain): fitted
    # when an opt-in diagnostic decode reads the statistic and its strength differs from both run strengths.
    release_correlation = float(site_correlation if confidence_correlation is None else confidence_correlation)
    label_strength = bool(label_errors) and float(LABEL_ERROR_CORRELATION) not in (
        float(site_correlation), release_correlation
    )
    raw_likelihoods = _unwrap_likelihoods(likelihoods)
    can_pin_tables = (
        len(panels) > 1
        and hasattr(raw_likelihoods, "pin_tables")
        and hasattr(raw_likelihoods, "table_bytes")
    )
    pinned_table_bytes = int(raw_likelihoods.table_bytes()) if can_pin_tables else 0
    pinned_tables = False
    with ExitStack() as table_stack:
        for component_index, panel in enumerate(panels):
            if label_continuity is not None:
                outcome = label_continuity[component_index]
                if outcome.accepted:
                    panel = relabel_rows(panel, outcome.row_maps)

            def _maybe_pin_tables() -> int:
                nonlocal cache_remaining, pinned_tables
                if (
                    can_pin_tables
                    and not pinned_tables
                    and component_index + 1 < len(panels)
                    and 0 < pinned_table_bytes <= cache_remaining
                ):
                    table_stack.enter_context(raw_likelihoods.pin_tables())
                    cache_remaining -= pinned_table_bytes
                    pinned_tables = True
                    return pinned_table_bytes
                return 0

            (component_likelihoods, component_observed, sites, columns), budget = _component_sources(
                panel,
                likelihoods,
                observed,
                panel.site_indices(),
                config,
                genetic_map,
                cache_remaining,
                on_resident=_maybe_pin_tables if (can_pin_tables and not pinned_tables) else None,
            )
            # From a resident copy the builder reads contig-wide per-site arrays at the copy's contig columns.
            component_builder = emission_builder
            if isinstance(emission_builder, ReadEmissionBuilder):
                component_builder = ProjectedBuilder(
                    emission_builder, genetic_map, copy_mass, site_correlation,
                    fixed_panel=label_continuity is not None,
                )
            builder = component_builder if columns is None else partial(component_builder, columns=columns)
            component_batch = fit_batch = batch_samples
            fit_workspace = READ_STATE_BATCH_BYTES
            hold_fit = None
            read_state, _ = _read_state(component_builder)
            pilot = read_state if isinstance(read_state, ProjectedBuilder) else None
            confidence = release_correlation != float(site_correlation)
            lease = _HeadroomLease()
            cache_owner = pilot.reads if pilot is not None else read_state
            cache_ceiling = cache_owner.cache_bytes if cache_owner is not None else 0
            try:
                planned_cores = 1

                def plan(fit_panel):
                    nonlocal planned_cores
                    states, bins = decoding_grid(fit_panel, config, genetic_map)
                    if not bins.n_bins:
                        lease.release()
                        planned_cores = max(1, batch_samples)
                        return batch_samples, batch_samples, None, READ_STATE_BATCH_BYTES
                    selected = emissions.contig_columns(np.asarray(sites, dtype=np.int64)[states.site_indices], columns)
                    cache_owner.cache_bytes = cache_ceiling
                    f_b, d_b, fits_b, coal_b, _, my_cores = _read_batches_with_cores(
                        read_state, selected, states, bins, component_likelihoods.shape[0], batch_samples,
                        int(confidence) + int(label_strength), budget, lease=lease, follow_task=follow_task,
                    )
                    planned_cores = my_cores
                    return f_b, d_b, fits_b, coal_b

                def maybe_replan(cur_panel):
                    """Refresh a changed grant before the next phase when no fitted tiling is retained."""
                    nonlocal fit_batch, component_batch, hold_fit, fit_workspace
                    if not follow_task or read_state is None:
                        return
                    cur_budget = thread_budget()
                    if cur_budget is None:
                        return
                    live_cores = max(1, int(cur_budget.threads()))
                    if live_cores != planned_cores:
                        fit_batch, component_batch, hold_fit, fit_workspace = plan(cur_panel)

                def read_batch_size():
                    # A restored path model can enter continuity before other tasks
                    # have vacated their cores. Check again during the long read sweeps.
                    maybe_replan(panel)
                    return component_batch

                if read_state is not None:
                    fit_batch, component_batch, hold_fit, fit_workspace = plan(panel)

                def fit(fit_panel, correlation):
                    corr = float(correlation)
                    maybe_replan(fit_panel)
                    return component_model(
                        fit_panel, component_likelihoods, component_observed, sites, config, genetic_map,
                        robustness_epsilon=epsilon, site_correlation=corr, batch_samples=fit_batch,
                        cache_emissions=(
                            _packed_bytes(fit_panel, component_likelihoods.shape[0], config, genetic_map) <= budget
                            if hold_fit is None else hold_fit
                        ),
                        emission_builder=builder, fit_workspace_bytes=fit_workspace,
                        amplitude_cache_bytes=pilot.amplitude_cache_bytes if pilot is not None else None,
                        copy_mass=copy_mass,
                    )

                # Progress records (resume after an interruption): the copying model, the label-continuity outcome, any
                # post-relabelling copying model, and each decoded sample batch, each published as soon as it is final and
                # bound to this painting's derivation.
                saved = None if progress is None else progress.load(f"c{component_index}/model")
                if saved is not None:
                    model = None if saved["model"] is None else from_payload(fidelity.ChainModel, saved["model"])
                else:
                    model = fit(panel, site_correlation)
                    if progress is not None:
                        progress.save(f"c{component_index}/model", dict(model=None if model is None else to_payload(model)))
                if label_continuity is not None:
                    painted = panel
                else:
                    saved = None if progress is None else progress.load(f"c{component_index}/continuity")
                    if saved is not None:
                        outcome = from_payload(LabelContinuity, saved["outcome"])
                        painted = relabel_rows(panel, outcome.row_maps) if outcome.accepted else panel
                    else:
                        maybe_replan(panel)
                        continuity_budget = budget
                        if read_state is not None:
                            packed = _packed_bytes(panel, component_likelihoods.shape[0], config, genetic_map)
                            continuity_budget = packed if packed <= budget else 0
                        if pilot is not None:
                            continuity_budget = min(continuity_budget, pilot.packed_budget)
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
                            read_batch_size=read_batch_size if follow_task and read_state is not None else None,
                            # The continuity screen and release use this space at separate times.
                            emission_cache_bytes=continuity_budget,
                        )
                        if progress is not None:
                            progress.save(f"c{component_index}/continuity", dict(outcome=to_payload(outcome)))
                if label_continuity is None and outcome.accepted:
                    if pilot is not None:
                        pilot.clear()
                    if read_state is not None:
                        fit_batch, component_batch, hold_fit, fit_workspace = plan(painted)
                    saved = None if progress is None else progress.load(f"c{component_index}/relabelled_model")
                    if saved is not None:
                        model = None if saved["model"] is None else from_payload(fidelity.ChainModel, saved["model"])
                    else:
                        pre_model = model
                        post_model = fit(painted, site_correlation)
                        model = blend_chain_model(
                            pre_model,
                            post_model,
                            outcome,
                            painted,
                            config,
                            genetic_map,
                            reference_only=reference_only,
                        )
                        if progress is not None:
                            progress.save(
                                f"c{component_index}/relabelled_model",
                                dict(model=None if model is None else to_payload(model)),
                            )
                if model_sink is not None:
                    model_sink(component_index, model)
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
                maybe_replan(painted)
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
                    emission_cache_bytes=budget if pilot is None else pilot.packed_budget,
                    batch_samples=component_batch,
                    reverse=reverse,
                    emission_builder=builder,
                    progress=progress,
                    progress_key=f"c{component_index}",
                    label_errors=label_errors,
                    reference_only=reference_only,
                    copy_mass=copy_mass,
                )
                if decoding.packed_emissions is not None:
                    cache_remaining = max(0, cache_remaining - decoding.packed_emissions.nbytes)
                components.append(release_component(painted, decoding, config, census_sink=census_sink))
                continuity.append(outcome)
                # Release-only paths, masks and posterior gates end here, before the next component, as does its resident
                # evidence copy.
                del decoding
                component_likelihoods = None
                component_observed = None
            finally:
                if pilot is not None:
                    pilot.clear()
                if cache_owner is not None:
                    cache_owner.cache_bytes = cache_ceiling
                    cache_owner.table_cache_bytes = READ_TABLE_CACHE_BYTES
                lease.release()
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
        * (NOMINAL_WINDOW_SITES - 1),
        path_divisor=1.0 + site_correlation * (NOMINAL_WINDOW_SITES - 1),
    )
