"""Compose a single family-phase component through both solves and their release.

Owns the FP01-FP21 transition sequence; must not read files, clocks, environment,
choose a worker count, or alter search budgets. Method: docs/methods/family_phase.md.
Declared phase -> painting dependency: binned_emissions, design_effect, gather_sites,
unpack_emissions and state_alt_probabilities, through science.painting.api.
The two solves retain their distinct search orders; the release is asymmetric in
orientation and uses the default solve's calls wherever both solves agree.
"""

from __future__ import annotations

import mmap
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from threading import Lock
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast

import numpy as np

from ...contracts.likelihoods import gather_likelihoods
from ...contracts.phase import (
    AgreedRelease,
    AlleleUncertainty,
    MeiosisChain,
    PhaseComponentInputs,
    PhaseComponentResult,
    PhaseComponentState,
    PhaseSolve,
    SampleRelease,
)
from ...contracts.roles import record_field

if TYPE_CHECKING:
    from ...contracts.pedigree import ParentEdges
    from ...contracts.phase import PhasedSamples
from ..painting.api import (
    binned_emissions,
    design_effect,
    gather_sites,
    informative_sites,
    mix_window,
    read_design_effect,
    state_alt_probabilities,
    unpack_emissions,
)
from .agreement import (
    agreed_bin_resets,
    agreement,
    align_unlinked_parent_segments,
    edge_chains,
    noncopy_support,
    noncopy_weight,
    unanchored_frame_bins,
    withhold_local_phase,
)
from .allele_evidence import allele_evidence, allele_prior, flip_probabilities
from .inputs import _state_allele_probs, _state_alleles, _state_alleles_and_mixture_floor, edge_rates
from .junctions import JunctionInputs, junction_candidates, withheld_joins
from .kernels import _NEG_E_F32, _NEG_E_THRESHOLD, unpack_emissions_f32
from .model import LabelModel
from .painting_inputs import component_bin_edges, paint_parity_scores, tie_boundaries, tie_break_bins
from .parameters import CAL_REF_RATE_FLOOR, MEIOSIS_RESET_TOLERANCE, SITE_WINDOW, PhaseParameters
from .release import (
    ReleaseInputs,
    compute_parent_state_only,
    release_sample_with_refine,
)
from .switch_refine import (
    CalibrationReference,
    ParentHomologues,
    SwitchRefineContext,
    component_site_morgans,
    copy_switch_rate_from_reset,
    interior_bin_weights,
    interior_release_epsilon,
    topological_waves,
)

__all__ = ["PhaseWorkspace", "phase_component", "component_emissions", "component_bin_design_effect"]


_MemoValue = TypeVar("_MemoValue")


class PhaseMemo(Protocol):
    """Exact unit reuse, with noncomputing lookup and independent publication."""

    def __call__(self, unit: tuple, compute: Callable[[], _MemoValue]) -> _MemoValue: ...

    def lookup(self, unit: tuple) -> Any | None: ...

    def save(self, unit: tuple, value: Any) -> None: ...


@dataclass(frozen=True)
class PhaseWorkspace:
    """Explicit release storage capability: whole arrays or complete-bin projections.

    Site evidence is a supplied ndarray (possibly memory mapped); the stage owns
    its lifetime. Carrier evidence always uses its fixed EVIDENCE_CHUNK boundaries. The optional
    map capability returns results in input order; it cannot choose arithmetic order.
    The optional memo returns an exact unit value or calls compute once. Units are
    (component, "solve"), (component, "release", batch), and (component, "component").
    A supplied memo requires the stage's fixed positive release_batch in samples;
    batches are storage units only. All pending releases share the same map and
    CPU authority; completed batches are published in completion order.
    """

    windowed: bool = record_field("diagnostic", units="1", dtype="bool", stored=False, default=False)
    scores: bool = record_field("diagnostic", units="1", dtype="bool", stored=False, default=True)
    prepare_likelihoods: Callable[..., np.ndarray] | None = record_field(
        "diagnostic", units="1", dtype="Callable[..., np.ndarray] | None", stored=False, default=None
    )
    map_work: Callable[..., list[Any]] | None = record_field(
        "diagnostic", units="1", dtype="Callable[..., list[Any]] | None", stored=False, default=None
    )
    # ``concurrent(functions)`` runs each function(map_work) at once, each with a map over its own CPU share, and
    # returns their results in order: independent solves map their block waves.
    concurrent: Callable[..., list[Any]] | None = record_field(
        "diagnostic", units="1", dtype="Callable[..., list[Any]] | None", stored=False, default=None
    )
    # The stage supplies this capability where elastic release intervals repay
    # per-sample admission. Otherwise releases share reusable map workers.
    concurrent_releases: Callable[..., list[Any]] | None = record_field(
        "diagnostic", units="1", dtype="Callable[..., list[Any]] | None", stored=False, default=None
    )
    memo: PhaseMemo | None = record_field("diagnostic", units="1", dtype="PhaseMemo | None", stored=False, default=None)
    release_batch: int | None = record_field(
        "diagnostic", units="samples", dtype="int | None", stored=False, default=None
    )
    apply_read_state: Callable[[int, np.ndarray], None] | None = record_field(
        "diagnostic", units="1", dtype="Callable[[int, np.ndarray], None] | None", stored=False, default=None
    )

    corrected_rows: tuple[int, ...] = record_field(
        "diagnostic", units="sample indices", dtype="tuple[int, ...]", stored=False, default=()
    )
    read_carry_bp: np.ndarray | None = record_field(
        "diagnostic", units="bp", dtype="float64 | None", stored=False, default=None
    )
    calibration_reference: Any = record_field(
        "diagnostic", units="1", dtype="CalibrationReference | Callable | None", stored=False, default=None
    )
    prepare_yield: Callable[..., Any] | None = record_field(
        "diagnostic", units="1", dtype="Callable[..., PhaseYieldContext | None] | None", stored=False, default=None
    )
    discard_pages: Callable[[np.ndarray], None] | None = record_field(
        "diagnostic", units="1", dtype="Callable[[np.ndarray], None] | None", stored=False, default=None
    )


from ..shared.cohort import CohortColumns, dosage_frequencies, gather_laws
from ..shared.observation import background_likelihoods


def _window_chunks(
    window_index: np.ndarray, starts: np.ndarray, stops: np.ndarray, site_window: int
) -> list[tuple[int, int, np.ndarray]]:
    """Partition fine bins into runs of complete reference windows spanning at most ``site_window`` sites.

    A single reference window spanning more than ``site_window`` sites is emitted whole so every bin's
    reference-window design effect matches the full-component calculation identically.
    """
    n_bins = len(starts)
    win = np.asarray(window_index, dtype=np.int64)
    if win.ndim != 1 or len(win) != n_bins:
        from ...core.errors import InvariantError

        raise InvariantError(f"window_index must have shape ({n_bins},); got {win.shape}")
    if n_bins == 0:
        return []
    if n_bins > 1 and np.any(np.diff(win) < 0):
        from ...core.errors import InvariantError

        raise InvariantError("window_index must be non-decreasing")
    w_ends = np.r_[np.flatnonzero(win[1:] != win[:-1]) + 1, n_bins]
    chunks: list[tuple[int, int, np.ndarray]] = []
    wi = 0
    first = 0
    while wi < len(w_ends):
        last = int(w_ends[wi])
        wi += 1
        while wi < len(w_ends):
            candidate = int(w_ends[wi])
            if int(stops[candidate - 1]) - int(starts[first]) > site_window:
                break
            last = candidate
            wi += 1
        slice_win = win[first:last]
        local_win = np.empty(last - first, dtype=np.int64)
        local_win[0] = 0
        if last - first > 1:
            np.cumsum(slice_win[1:] != slice_win[:-1], out=local_win[1:])
        chunks.append((first, last, local_win))
        first = last
    return chunks


def component_bin_design_effect(
    inputs: PhaseComponentInputs, *, windowed: bool = False, map_work=None
) -> np.ndarray:
    """Return float64[N, B] per-sample, per-bin painting design effect.

    Always runs per sample over complete reference windows (bounded memory, bit-identical regardless of ``windowed``)
    and short-circuits to exact ones when ``site_correlation == 0.0``.
    """
    del windowed
    painted = inputs.painting
    samples = len(inputs.observations.sample_ids)
    starts, stops = painted.bins.starts, painted.bins.stops
    bins = len(starts)
    corr = float(painted.transitions.site_correlation)
    if samples == 0 or bins == 0 or corr == 0.0:
        return np.ones((samples, bins), dtype=np.float64)
    selected = np.searchsorted(inputs.observations.positions, painted.states.positions)
    if len(selected) == 0:
        return np.ones((samples, bins), dtype=np.float64)
    chunks = _window_chunks(painted.window_index, starts, stops, SITE_WINDOW)
    out = np.empty((samples, bins), dtype=np.float64)

    def fill(n: int) -> None:
        for first, last, local_win in chunks:
            left, right = int(starts[first]), int(stops[last - 1])
            gl, observed = gather_sites(
                inputs.observations.likelihoods, inputs.observations.observed, selected[left:right], slice(n, n + 1)
            )
            redraw = background_likelihoods(
                gl, gather_laws(inputs.observations.loo_frequencies, selected[left:right], slice(n, n + 1))
            )
            gl = mix_window(gl, redraw, painted.robustness_epsilon, painted.allele_misread)
            out[n : n + 1, first:last] = design_effect(
                gl, observed, starts[first:last] - left, corr, local_win, bin_stops=stops[first:last] - left
            )

    for _ in (map_work or map)(fill, range(samples)):
        pass
    return out


class _LazySampleDesignEffect:
    """Per-sample lazy reference-window design-effect lookup (A28-08).

    Supports ``bin_de_n[sb_z]`` identically to a ``float64[B]`` array, computing ``design_effect``
    only for the reference windows intersected by ``sb_z`` (zero work when sample ``n`` has no
    active switch zones). Thread-safe across concurrent solves via a per-sample lock and cache.
    """

    __slots__ = (
        "_inputs",
        "_sample",
        "_selected",
        "_starts",
        "_stops",
        "_w_starts",
        "_w_ends",
        "_bin_to_refwin",
        "_corr",
        "_n_bins",
        "_lock",
        "_values",
        "_done",
    )

    def __init__(
        self,
        inputs: PhaseComponentInputs,
        sample: int,
        selected: np.ndarray,
        starts: np.ndarray,
        stops: np.ndarray,
        w_starts: np.ndarray,
        w_ends: np.ndarray,
        bin_to_refwin: np.ndarray,
        corr: float,
    ) -> None:
        self._inputs = inputs
        self._sample = int(sample)
        self._selected = selected
        self._starts = starts
        self._stops = stops
        self._w_starts = w_starts
        self._w_ends = w_ends
        self._bin_to_refwin = bin_to_refwin
        self._corr = float(corr)
        self._n_bins = int(len(starts))
        self._lock = Lock()
        self._values: np.ndarray | None = None
        self._done: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int]:
        return (self._n_bins,)

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float64)

    def __len__(self) -> int:
        return self._n_bins

    def _ensure_windows(self, needed: np.ndarray) -> np.ndarray:
        with self._lock:
            if self._values is None:
                self._values = np.empty(self._n_bins, dtype=np.float64)
                self._done = np.zeros(len(self._w_starts), dtype=np.bool_)
            assert self._done is not None
            todo = needed[~self._done[needed]]
            if todo.size:
                painted = self._inputs.painting
                obs_in = self._inputs.observations
                n = self._sample
                # Coalesce adjacent uncached reference windows into runs <= SITE_WINDOW sites.
                i = 0
                m_todo = len(todo)
                while i < m_todo:
                    w0 = int(todo[i])
                    w1 = w0 + 1
                    first = int(self._w_starts[w0])
                    last = int(self._w_ends[w0])
                    i += 1
                    while i < m_todo and int(todo[i]) == w1:
                        cand_last = int(self._w_ends[w1])
                        if int(self._stops[cand_last - 1]) - int(self._starts[first]) > SITE_WINDOW:
                            break
                        last = cand_last
                        w1 += 1
                        i += 1
                    left, right = int(self._starts[first]), int(self._stops[last - 1])
                    if w1 - w0 == 1:
                        local_win = np.zeros(last - first, dtype=np.int64)
                    else:
                        lengths = self._w_ends[w0:w1] - self._w_starts[w0:w1]
                        local_win = np.repeat(np.arange(w1 - w0, dtype=np.int64), lengths)
                    gl, observed = gather_sites(
                        obs_in.likelihoods, obs_in.observed, self._selected[left:right], slice(n, n + 1)
                    )
                    redraw = background_likelihoods(
                        gl, gather_laws(obs_in.loo_frequencies, self._selected[left:right], slice(n, n + 1))
                    )
                    gl = mix_window(gl, redraw, painted.robustness_epsilon, painted.allele_misread)
                    self._values[first:last] = design_effect(
                        gl, observed, self._starts[first:last] - left, self._corr, local_win,
                        bin_stops=self._stops[first:last] - left,
                    )[0]
                    self._done[w0:w1] = True
            return self._values

    def __getitem__(self, key):
        idx = self._bin_to_refwin[key]
        if np.ndim(idx) == 0:
            needed = np.array([int(idx)], dtype=np.int64)
        else:
            idx_arr = np.asarray(idx, dtype=np.int64)
            if idx_arr.size == 0:
                return np.empty(idx_arr.shape, dtype=np.float64)
            needed = np.unique(idx_arr)
        values = self._ensure_windows(needed)
        return values[key]

    def __array__(self, dtype=None, copy=None):
        all_w = np.arange(len(self._w_starts), dtype=np.int64)
        arr = self._ensure_windows(all_w) if len(all_w) else np.empty(0, dtype=np.float64)
        return np.array(arr, dtype=dtype, copy=bool(copy)) if dtype is not None or copy else arr


def _lazy_component_bin_design_effect(inputs: PhaseComponentInputs) -> list[Any]:
    """Per-sample lazy design-effect views for switch-zone tempering (A28-08).

    Short-circuits to a shared read-only ones vector when ``site_correlation == 0.0`` and otherwise
    evaluates only the reference windows intersected by each sample's active switch zones.
    """
    painted = inputs.painting
    samples = len(inputs.observations.sample_ids)
    starts, stops = painted.bins.starts, painted.bins.stops
    bins = len(starts)
    corr = float(painted.transitions.site_correlation)
    if samples == 0 or bins == 0 or corr == 0.0:
        ones = np.ones(bins, dtype=np.float64)
        ones.flags.writeable = False
        return [ones] * samples
    selected = np.searchsorted(inputs.observations.positions, painted.states.positions)
    if len(selected) == 0:
        ones = np.ones(bins, dtype=np.float64)
        ones.flags.writeable = False
        return [ones] * samples
    win = np.asarray(painted.window_index, dtype=np.int64)
    if win.ndim != 1 or len(win) != bins:
        from ...core.errors import InvariantError

        raise InvariantError(f"window_index must have shape ({bins},); got {win.shape}")
    if bins > 1 and np.any(np.diff(win) < 0):
        from ...core.errors import InvariantError

        raise InvariantError("window_index must be non-decreasing")
    w_ends = np.r_[np.flatnonzero(win[1:] != win[:-1]) + 1, bins].astype(np.int64)
    w_starts = np.r_[0, w_ends[:-1]].astype(np.int64)
    bin_to_refwin = np.repeat(np.arange(len(w_starts), dtype=np.int64), w_ends - w_starts)
    return [
        _LazySampleDesignEffect(inputs, n, selected, starts, stops, w_starts, w_ends, bin_to_refwin, corr)
        for n in range(samples)
    ]


# Above 128 MiB of dense float64 emissions, recomputes stream sample-by-sample through
# _fill_windowed_emissions so peak RAM never holds concurrent full gl + background + emissions (A36-03).
_COMPACT_EMISSION_WINDOW_BYTES = 128 << 20
# Above 256 MiB, use the caller's optional ``allocate`` callback (e.g. file-backed mapped_array) for
# dense emissions and unpack packed_emissions in bounded sample chunks.
_EMISSION_ALLOC_BYTES = 256 << 20
# Target budget for concurrent SampleRelease + AgreedRelease arrays per wave sub-batch in phase_contig.
_RELEASE_STREAM_BUDGET_BYTES = 256 << 20


def component_emissions(
    inputs: PhaseComponentInputs, *, recompute: bool = False, windowed: bool = False,
    corrected_rows: tuple[int, ...] = (), map_work=None,
    read_carry_bp: np.ndarray | None = None, dtype: Any = np.float64,
    allocate: Callable[..., np.ndarray] | None = None,
) -> np.ndarray:
    """Return float64 (or compact float32) [N,S,S,M] tempered emissions; mutate no input (FP01, A36-03).

    The packed cache uses the original likelihoods. Refresh corrected rows using their new likelihoods and
    informative-site design weights at painting's confidence strength (using read_design_effect when
    ``read_carry_bp`` is provided so scalar emissions match the read-state HMM's D_eff, M-B17). Without the cache
    (or with recompute), recompute all rows. Resident: all samples and sites at once. Windowed: one sample
    at a time, in runs of complete reference windows spanning at most SITE_WINDOW sites (a reference window
    longer than that is read whole), so only one sample's window of evidence is ever copied. Every bin's emission
    and design effect depend only on that sample's sites in its reference window, so both routes give the same values.
    When ``dtype=np.float32`` is requested, packed caches unpack directly into float32 and large recomputes stream
    sample-by-sample so peak RAM never allocates a dense float64[N, S^2, M] buffer.
    When ``allocate`` is supplied and the dense tensor exceeds ``_EMISSION_ALLOC_BYTES``, the output buffer is
    obtained via ``allocate(shape, 0, dtype=dtype)`` and packed caches unpack in bounded sample chunks.
    """
    painted = inputs.painting
    samples = len(inputs.observations.sample_ids)
    states = painted.states.n_states
    target_dtype = np.dtype(dtype)
    is_f32 = target_dtype == np.float32
    cached = None
    if painted.packed_emissions is not None and not recompute:
        n_bins_p = int(painted.packed_emissions.shape[2])
        dense_bytes_p = samples * states * states * n_bins_p * target_dtype.itemsize
        if allocate is not None and dense_bytes_p > _EMISSION_ALLOC_BYTES and dense_bytes_p > 0:
            cached = allocate((samples, states * states, n_bins_p), 0, dtype=target_dtype)
            row_bytes = states * states * n_bins_p * target_dtype.itemsize
            chunk_n = max(1, _EMISSION_ALLOC_BYTES // row_bytes)
            unpack_fn = unpack_emissions_f32 if is_f32 else unpack_emissions
            for s0 in range(0, samples, chunk_n):
                s1 = min(samples, s0 + chunk_n)
                part = unpack_fn(painted.packed_emissions[s0:s1], states)
                cached[s0:s1] = part
                del part
        else:
            cached = (
                unpack_emissions_f32(painted.packed_emissions, states)
                if is_f32
                else unpack_emissions(painted.packed_emissions, states)
            )
        if not corrected_rows:
            return cached.reshape(samples, states, states, -1)
    selected = np.searchsorted(inputs.observations.positions, painted.states.positions)
    probabilities = state_alt_probabilities(painted.states.named_alleles)
    carry = None if read_carry_bp is None else np.asarray(read_carry_bp, dtype=np.float64)
    if cached is not None:
        _fill_windowed_emissions(
            inputs, selected, probabilities, corrected_rows, cached, map_work, read_carry_bp=carry,
        )
        return cached.reshape(samples, states, states, -1)
    n_bins = len(painted.bins.starts)
    dense_f64_bytes = samples * states * states * n_bins * 8
    dense_bytes = samples * states * states * n_bins * target_dtype.itemsize
    use_alloc = allocate is not None and dense_bytes > _EMISSION_ALLOC_BYTES and dense_bytes > 0
    if windowed or use_alloc or dense_f64_bytes > _COMPACT_EMISSION_WINDOW_BYTES:
        emissions = (
            allocate((samples, states**2, n_bins), 0, dtype=target_dtype)
            if use_alloc
            else np.empty((samples, states**2, n_bins), dtype=target_dtype)
        )
        _fill_windowed_emissions(
            inputs, selected, probabilities, range(samples), emissions, map_work, read_carry_bp=carry,
        )
        return emissions.reshape(samples, states, states, -1)
    gl, observed = gather_sites(inputs.observations.likelihoods, inputs.observations.observed, selected)
    background = background_likelihoods(gl, gather_laws(inputs.observations.loo_frequencies, selected))
    gl = mix_window(gl, background, painted.robustness_epsilon, painted.allele_misread)
    emissions = binned_emissions(
        gl,
        observed,
        probabilities,
        painted.states.background_frequency,
        painted.bins.starts,
        painted.bins.stops,
        log_floor=painted.emission_log_floor,
    )
    if carry is None:
        de = design_effect(
            gl,
            observed,
            painted.bins.starts,
            painted.transitions.site_correlation,
            np.asarray(painted.window_index, dtype=np.int64),
            bin_stops=painted.bins.stops,
        )
    else:
        de = read_design_effect(
            inputs.observations.positions[selected],
            informative_sites(gl, observed),
            painted.bins.starts,
            painted.bins.stops,
            np.asarray(painted.window_index, dtype=np.int64),
            painted.transitions.site_correlation,
            carry,
        )
    emissions /= de[:, None, :]
    if is_f32:
        emissions = np.where((emissions <= _NEG_E_THRESHOLD) & np.isfinite(emissions), _NEG_E_F32, emissions).astype(
            np.float32, copy=False,
        )
    return emissions.reshape(samples, states, states, -1)


def _fill_windowed_emissions(
    inputs: PhaseComponentInputs, selected: np.ndarray, probabilities: np.ndarray,
    rows: tuple[int, ...] | range, emissions: np.ndarray, map_work,
    *, read_carry_bp: np.ndarray | None = None,
) -> None:
    """Fill selected rows, one sample and one run of complete reference windows at a time."""
    painted = inputs.painting
    starts, stops = painted.bins.starts, painted.bins.stops
    background = painted.states.background_frequency
    chunks = _window_chunks(painted.window_index, starts, stops, SITE_WINDOW)
    is_f32 = emissions.dtype == np.float32

    def fill(n):
        for first, last, local_win in chunks:
            left, right = int(starts[first]), int(stops[last - 1])
            gl, observed = gather_sites(
                inputs.observations.likelihoods, inputs.observations.observed, selected[left:right], slice(n, n + 1)
            )
            redraw = background_likelihoods(
                gl, gather_laws(inputs.observations.loo_frequencies, selected[left:right], slice(n, n + 1)),
            )
            gl = mix_window(gl, redraw, painted.robustness_epsilon, painted.allele_misread)
            raw = binned_emissions(
                gl,
                observed,
                probabilities[:, left:right],
                background[left:right],
                starts[first:last] - left,
                stops[first:last] - left,
                log_floor=painted.emission_log_floor,
            )
            if read_carry_bp is None:
                de = design_effect(
                    gl, observed, starts[first:last] - left, painted.transitions.site_correlation, local_win,
                    bin_stops=stops[first:last] - left,
                )
            else:
                de = read_design_effect(
                    inputs.observations.positions[selected[left:right]],
                    informative_sites(gl, observed),
                    starts[first:last] - left,
                    stops[first:last] - left,
                    local_win,
                    painted.transitions.site_correlation,
                    np.array([read_carry_bp[n]], dtype=np.float64),
                )
            raw /= de[:, None, :]
            if is_f32:
                raw = np.where((raw <= _NEG_E_THRESHOLD) & np.isfinite(raw), _NEG_E_F32, raw).astype(
                    np.float32, copy=False,
                )
            emissions[n : n + 1, :, first:last] = raw

    for _ in (map_work or map)(fill, rows):
        pass


def _solve_one(model, map_work=None):
    model.solve(map_work=map_work)
    return model


def _solve_models(inputs, parameters, emissions, rates, map_work=None, concurrent=None):
    """Default then mirror, with the specified sample and pairing search orders (FP05-FP09)."""
    parents = np.full((len(inputs.observations.sample_ids), 2), -1, dtype=np.int64)
    edges = inputs.pedigree
    for parent, child, slot in zip(edges.parents, edges.children, edges.slots, strict=False):
        parents[int(child), int(slot)] = int(parent)
    models = tuple(
        LabelModel(
            emissions,
            parents,
            rates.reset,
            rates.theta_m,
            rates.alpha,
            rates.beta,
            parameters,
            reverse=reverse,
            destination=rates.destination,
        )
        for reverse in (False, True)
    )
    if map_work is None:
        for model in models:
            model.solve()
    elif concurrent is not None:
        # Both solves at once, each running its blocks in conflict-free waves on its CPU share.
        models = tuple(concurrent([partial(_solve_one, model) for model in models]))
    else:
        models = tuple(map_work(_solve_one, models))
    return models, parents


def _forced_breaks(inputs, models, parents, bin_edges, painting_ties, *, ties=None, theta_m=None):
    """Union junctions, parental-pairing ambiguity and painting ties; only isolated ties may bridge (FP10-FP12)."""
    model, mirror = models
    bins = inputs.painting.bins
    bin_dm = np.asarray(inputs.genetic_map.distance_morgans, dtype=np.float64)
    bin_centers = np.asarray(bins.centers, dtype=np.float64)
    bin_sites = np.asarray(bins.stops - bins.starts, dtype=np.int64)
    final = [
        JunctionInputs(
            m.X, m.V, m.E, m.par, m.config, bin_dm, bin_centers, bin_sites,
            theta_m=m.theta_m if theta_m is None else theta_m,
        )
        for m in models
    ]
    support = [{}, {}]
    junctions = [junction_candidates(state, scores=weights) for state, weights in zip(final, support, strict=True)]
    withheld = withheld_joins(final[0], junctions[0], scores=support[0])
    for sample, j_bins in withheld_joins(final[1], junctions[1], scores=support[1]).items():
        withheld[sample] = sorted(set(withheld.get(sample, ())) | set(j_bins))
    pairing = {}
    for solved in models:
        for parent, edge in solved.ambiguous_pairings():
            for child in [parent] + solved.children_of(parent):
                pairing.setdefault(child, set()).add(int(edge))
    positions = inputs.observations.positions
    if ties is None:
        ties = tie_break_bins((inputs.painting,), positions, parents, bin_edges, boundaries=painting_ties)
    break_bins, tie_cuts = [], []
    for sample in range(len(parents)):
        tie_bins = ties[sample]
        joins = set(withheld.get(sample, ()))
        pairs = {b for b in pairing.get(sample, ()) if 0 < b < model.B}
        break_bins.append(tuple(sorted(tie_bins | joins | pairs)))
        tie_cuts.append(tuple(sorted(tie_bins - joins - pairs)))
    return junctions, withheld, pairing, tuple(break_bins), tuple(tie_cuts)


def _release_sites(inputs, bin_edges, bins):
    """Project refit alleles only onto evidence sites inside the painted bins (FP13)."""
    positions, source = inputs.observations.positions, inputs.refit.positions
    columns = np.searchsorted(source, positions)
    valid = columns < len(source)
    valid[valid] &= source[columns[valid]] == positions[valid]
    site_bins = np.searchsorted(bin_edges, positions, side="right") - 1
    indices = np.flatnonzero(valid & (site_bins >= 0) & (site_bins < bins))
    alleles = _state_alleles(inputs.painting.states, inputs.refit.inference, inputs.painting.states.n_states)
    panel_columns = columns[indices]
    return indices, site_bins[indices], alleles[:, panel_columns], panel_columns


def _release_sites_with_mix(inputs, bin_edges, bins):
    """Project refit alleles and continuous within-class allele mixture floor onto release sites (FP13, D10-06)."""
    positions, source = inputs.observations.positions, inputs.refit.positions
    columns = np.searchsorted(source, positions)
    valid = columns < len(source)
    valid[valid] &= source[columns[valid]] == positions[valid]
    site_bins = np.searchsorted(bin_edges, positions, side="right") - 1
    indices = np.flatnonzero(valid & (site_bins >= 0) & (site_bins < bins))
    alleles, mix_floor = _state_alleles_and_mixture_floor(
        inputs.painting.states, inputs.refit.inference, inputs.painting.states.n_states
    )
    panel_columns = columns[indices]
    site_mix = mix_floor[:, panel_columns]
    if not np.any(site_mix > 0.0):
        site_mix = None
    return indices, site_bins[indices], alleles[:, panel_columns], panel_columns, site_mix


def _uncertainty(
    model,
    inputs,
    site_bins,
    site_alleles,
    site_gl,
    site_cohort,
    map_work=None,
    yield_ctx=None,
    *,
    prior_bounds: tuple[float, float],
    mix_flips: np.ndarray | None = None,
):
    """Allele uncertainty with fixed chunk and carrier addition order (FP14, D10-06).

    ``map_work`` runs the fixed chunks concurrently.
    """
    epsilon = inputs.painting.robustness_epsilon
    excluded = inputs.observations.excluded
    evidence = allele_evidence(
        model.X, site_bins, site_alleles, site_gl, excluded, epsilon, site_cohort,
        map_work=map_work, allele_misread=inputs.painting.allele_misread, yield_ctx=yield_ctx,
        founder_weights=inputs.observations.founder_weights,
    )
    prior = allele_prior(inputs.refit.prior_ones, inputs.refit.prior_called, prior_bounds=prior_bounds)
    flips = flip_probabilities(evidence, site_alleles, prior)
    if mix_flips is not None:
        flips = np.maximum(flips, mix_flips)
    return AlleleUncertainty(evidence, flips, prior)


def _component_copy_switch_rate(transitions, bin_distance_morgans: np.ndarray) -> float:
    """Copying-process reset rate (Morgan^-1) from painting's switch_rate, else median -log1p(-reset)/d_m, fallback 1.0."""
    return copy_switch_rate_from_reset(
        transitions.reset, bin_distance_morgans, explicit=getattr(transitions, "switch_rate", None),
    )


def _resolve_calibration_reference(source: Any) -> Any:
    if source is None:
        return None
    value = source() if callable(source) else source
    if value is None:
        return None
    if isinstance(value, CalibrationReference) or callable(getattr(value, "iter_shards", None)):
        return value
    if isinstance(value, tuple) and len(value) == 3:
        return CalibrationReference(value[0], value[1], value[2])
    return CalibrationReference(value["coefficients"], value["offsets"], value["markers"])


def _release_wave_item(item, map_work=None):
    """Run one sample in its topological wave: full release or resume-only parent state."""
    solve_idx, sample, arguments, refine_ctx, is_pending, completed = item
    model, n, context = arguments
    if is_pending:
        release, parent_state = release_sample_with_refine(model, n, context, refine=refine_ctx, map_work=map_work)
        if completed is not None:
            completed(solve_idx, sample, release)
        return solve_idx, sample, release, parent_state, True
    parent_state = compute_parent_state_only(model, n, context, refine_ctx)
    return solve_idx, sample, None, parent_state, False


def _index_key(indices: np.ndarray) -> slice | np.ndarray:
    """Return a zero-copy contiguous ``slice`` for strictly consecutive ``indices``, else ``indices``."""
    length = len(indices)
    if length == 0:
        return slice(0, 0)
    first = int(indices[0])
    last = int(indices[-1])
    if last - first + 1 == length and (length <= 1 or bool(np.all(np.diff(indices) == 1))):
        return slice(first, last + 1)
    return indices


def _sample_noncopy_high(
    par_row: np.ndarray,
    chains_pair: tuple[np.ndarray, ...],
    support_map: dict[int, tuple[np.ndarray, ...]],
    threshold: float,
    n_bins: int,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Per-sample propagated noncopy weight and slot supports, matching the dense pass."""
    if n_bins <= 0:
        empty = np.zeros(0, dtype=bool)
        return empty, tuple(np.zeros((2, 0), dtype=np.float64) for _ in chains_pair)
    high = np.ones(n_bins, dtype=np.float64)
    supports: list[np.ndarray] = []
    for solve_idx, chain in enumerate(chains_pair):
        sup = np.zeros((2, n_bins), dtype=np.float64)
        for slot in range(2):
            parent = int(par_row[slot])
            if parent >= 0:
                q0, q1 = chain[slot, 0], chain[slot, 1]
                psup = support_map[parent][solve_idx]
                sup[slot] = (1.0 - (q0 + q1)) + q0 * psup[0] + q1 * psup[1]
        np.minimum(high, sup.max(axis=0), out=high)
        supports.append(sup)
    return noncopy_weight(high, threshold), tuple(supports)


def _orientation_flip_starts(
    set_starts: np.ndarray,
    breaks_a: tuple[int, ...],
    breaks_b: tuple[int, ...],
    site_bin: np.ndarray,
) -> np.ndarray:
    """Subset of ``set_starts`` caused by relative solve-orientation flips (excluding bin-edge cuts)."""
    if len(set_starts) == 0 or len(site_bin) == 0:
        return np.empty(0, dtype=np.int64)
    if not breaks_a and not breaks_b:
        return set_starts
    cut_bins = np.asarray(sorted(set(breaks_a) | set(breaks_b)), dtype=np.int64)
    first_sites = np.searchsorted(site_bin, cut_bins, side="left")
    first_sites = first_sites[first_sites < len(site_bin)]
    if len(first_sites) == 0:
        return set_starts
    if len(first_sites) > 1:
        first_sites = first_sites[np.r_[True, first_sites[1:] != first_sites[:-1]]]
    return np.setdiff1d(set_starts, first_sites, assume_unique=True)


def _agreed_bin_resets_from_flips(
    breaks_a: tuple[int, ...],
    breaks_b: tuple[int, ...],
    calls_s: np.ndarray,
    und_s: np.ndarray,
    flip_starts: np.ndarray,
    site_bin: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute ``agreed_bin_resets`` after deferred ``withhold_local_phase`` without retaining both solves' calls."""
    reset = np.zeros(max(0, n_bins), dtype=bool)
    blocked = np.zeros(max(0, n_bins), dtype=bool)
    if n_bins <= 0:
        return reset, blocked
    for c in (*breaks_a, *breaks_b):
        ci = int(c)
        if 0 < ci < n_bins:
            reset[ci] = True
    if len(site_bin) == 0:
        return reset, blocked
    bin_seg = np.cumsum(reset)
    phased = (calls_s[:, 0] >= 0) & (calls_s[:, 1] >= 0) & (calls_s[:, 0] != calls_s[:, 1]) & ~und_s
    phased_idx = np.flatnonzero(phased)
    if len(phased_idx) >= 2:
        p_bins = site_bin[phased_idx]
        p_seg = bin_seg[p_bins]
        p_flip = (np.searchsorted(flip_starts, phased_idx, side="right") & 1).astype(bool)
        changed = (p_seg[1:] == p_seg[:-1]) & (p_flip[1:] != p_flip[:-1])
        for k in np.flatnonzero(changed):
            b_prev = int(p_bins[k])
            b_cur = int(p_bins[k + 1])
            if b_cur == b_prev:
                blocked[b_cur] = True
                reset[b_cur] = True
                if b_cur + 1 < n_bins:
                    reset[b_cur + 1] = True
            else:
                reset[b_prev + 1 : b_cur + 1] = True
    return reset, blocked


def _edge_chain_one(
    parent: int,
    slot: int,
    chain0: np.ndarray,
    chain1: np.ndarray,
    model_views: tuple[Any, Any],
    par: np.ndarray,
    base_reset: np.ndarray,
    starts_p: tuple[np.ndarray, np.ndarray],
    starts_c: tuple[np.ndarray, np.ndarray],
    unanchored_p: np.ndarray | None,
    tau: float,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-edge meiosis chain ``(source, support, reset)`` matching ``agreement.edge_chains``."""
    if n_bins <= 0:
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)
    a, b = chain0[slot], chain1[slot]
    reset = base_reset | starts_p[0] | starts_c[0]
    blocked = starts_p[1] | starts_c[1]
    flip = np.zeros(n_bins, dtype=bool)
    x_mat, y_mat = model_views[0].X[parent], model_views[1].X[parent]
    if np.all(par[parent] < 0):
        reset, blocked, flip = align_unlinked_parent_segments(x_mat, y_mat, reset, blocked, unanchored_p)
    blocked |= (np.where(flip, y_mat[1], y_mat[0]) != x_mat[0]) | (np.where(flip, y_mat[0], y_mat[1]) != x_mat[1])
    va = np.where(a[0] >= tau, 0, np.where(a[1] >= tau, 1, -1))
    vb = np.where(b[0] >= tau, 0, np.where(b[1] >= tau, 1, -1))
    vb = np.where((vb >= 0) & flip, 1 - vb, vb)
    source = np.where((va >= 0) & (va == vb) & ~blocked, va, -1).astype(np.int8)
    support = np.where(source >= 0, np.minimum(np.maximum(a[0], a[1]), np.maximum(b[0], b[1])), 0.0).astype(
        np.float32
    )
    return source, support, reset


def _prepare_release_context(
    solves, inputs, sites, breaks, uncertainties, parameters, workspace, *, bin_edges, site_indices, yield_ctx,
    mix_flips: np.ndarray | None = None,
):
    """Build shared per-component release metadata and per-sample job arguments for pending releases."""
    # Interior departure rate from painting's saved cal_ref[sw >= 2] (no-op fallback to saved eps if absent)
    saved_eps = float(inputs.painting.robustness_epsilon)
    eps_release = saved_eps
    if workspace.calibration_reference is not None and saved_eps > CAL_REF_RATE_FLOOR and len(inputs.observations.positions) > 0:
        cal_ref = _resolve_calibration_reference(workspace.calibration_reference)
        if cal_ref is not None:
            bin_sites = np.asarray(inputs.painting.bins.stops - inputs.painting.bins.starts, dtype=np.int64)
            interior = interior_bin_weights(
                solves[0].X,
                solves[1].X,
                bin_distance_morgans=inputs.genetic_map.distance_morgans,
                bin_site_counts=bin_sites,
            )
            obs_bins = np.searchsorted(bin_edges, inputs.observations.positions, side="right") - 1
            obs_bins = np.where((obs_bins >= 0) & (obs_bins < solves[0].B), obs_bins, -1).astype(np.int64)
            abs_idx = np.asarray(inputs.observations.absolute_site_indices, dtype=np.int64)
            abs_lo = int(abs_idx.min())
            abs_hi = int(abs_idx.max())
            span = abs_hi - abs_lo + 1
            if span == len(abs_idx) and (len(abs_idx) <= 1 or bool(np.all(np.diff(abs_idx) == 1))):
                bins_by_abs = obs_bins
            else:
                bins_by_abs = np.full(span, -1, dtype=np.int64)
                bins_by_abs[abs_idx - abs_lo] = obs_bins
            eps_release = interior_release_epsilon(
                cal_ref, abs_lo, bins_by_abs, interior, inputs.painting.allele_misread, saved_eps
            )
            del cal_ref

    site_bins = sites[0]
    n_bins = solves[0].B
    # A28-08: evaluate per-sample bin design effects lazily only on reference windows intersecting switch zones.
    bin_de = _lazy_component_bin_design_effect(inputs)
    site_pos = np.ascontiguousarray(inputs.observations.positions[site_indices], dtype=np.int64)
    bin_cum = inputs.genetic_map.bin_cum_morgans
    if inputs.genetic_map.site_cum_morgans is not None:
        raw_site_m = np.asarray(inputs.genetic_map.site_cum_morgans, dtype=np.float64)
        if raw_site_m.ndim != 1 or len(raw_site_m) != len(inputs.observations.positions):
            from ...core.errors import InvariantError

            raise InvariantError("PhaseMap.site_cum_morgans length differs from observations.positions")
        site_cum_morgans = np.ascontiguousarray(raw_site_m[site_indices], dtype=np.float64)
    else:
        bin_cum = np.r_[0.0, np.cumsum(inputs.genetic_map.distance_morgans)]
        site_cum_morgans = component_site_morgans(
            site_pos, inputs.painting.bins.centers, inputs.genetic_map.distance_morgans
        )
    offsets = np.r_[0, np.cumsum(np.bincount(site_bins, minlength=n_bins), dtype=np.int64)]
    bin_first, bin_last = offsets[:-1], offsets[1:]
    jobs = [
        _release_arguments(
            solved, inputs, sites, breaks, uncertainty, parameters, workspace,
            eps_release=eps_release, yield_ctx=yield_ctx, mix_flips=mix_flips,
        )
        for solved, uncertainty in zip(solves, uncertainties, strict=True)
    ]
    copy_switch_rate = _component_copy_switch_rate(inputs.painting.transitions, inputs.genetic_map.distance_morgans)
    from .inputs import index_protected

    protected_index = index_protected(inputs.genetic_map.protected)
    return bin_de, site_pos, site_cum_morgans, bin_first, bin_last, jobs, copy_switch_rate, protected_index, bin_cum


def _sample_releases(
    solves, inputs, sites, breaks, uncertainties, parameters, workspace, *, bin_edges, site_indices, yield_ctx=None,
    mix_flips: np.ndarray | None = None,
):
    """Release samples in topological generation waves W_0, W_1, ... across both solves (FP15-FP19, AB_cap).

    Within each wave, samples from both solves are independent and run concurrently through one shared map.
    Each sample frees its transient [B, S, S] and sparse switch-zone posteriors on return; only parents with
    pending descendants retain compact O(B * S) bin marginals plus ~1% switch-zone site marginals until their
    children's waves finish. Memo resume recomputes only compact parent states for already-saved ancestors.
    """
    n_solves = len(solves)
    samples = solves[0].N
    releases: list[list[Any]] = [[None] * samples for _ in range(n_solves)]
    if samples == 0:
        return tuple(() for _ in range(n_solves))

    completed = None
    if workspace.memo is None:
        pending_samples: set[int] = set(range(samples))
    else:
        batch = workspace.release_batch
        if type(batch) is not int or batch <= 0:
            from ...core.errors import InvariantError

            raise InvariantError("phase memo requires a positive release batch size")

        remaining: dict[int, int] = {}
        existing_batches: set[int] = set()
        pending_samples = set()
        for number, first in enumerate(range(0, samples, batch)):
            end = min(first + batch, samples)
            saved = workspace.memo.lookup((inputs.component, "release", number))
            if saved is not None and workspace.scores and any(r.scores is None for pair in saved for r in pair):
                existing_batches.add(number)
                saved = None
            if saved is None:
                remaining[number] = n_solves * (end - first)
                pending_samples.update(range(first, end))
            else:
                for output, values in zip(releases, saved, strict=True):
                    output[first:end] = values
        if not pending_samples:
            return tuple(tuple(values) for values in releases)
        guard = Lock()

        def completed(solve, sample, value):
            number = sample // batch
            ready = None
            with guard:
                releases[solve][sample] = value
                remaining[number] -= 1
                if remaining[number] == 0:
                    first = number * batch
                    ready = tuple(tuple(values[first : first + batch]) for values in releases)
            if ready is not None and number not in existing_batches:
                workspace.memo.save((inputs.component, "release", number), ready)

    bin_de, site_pos, site_cum_morgans, bin_first, bin_last, jobs, copy_switch_rate, protected_index, bin_cum = (
        _prepare_release_context(
            solves, inputs, sites, breaks, uncertainties, parameters, workspace,
            bin_edges=bin_edges, site_indices=site_indices, yield_ctx=yield_ctx, mix_flips=mix_flips,
        )
    )

    par = solves[0].par
    waves = topological_waves(par)
    wave_of = [0] * samples
    for wave_idx, wave in enumerate(waves):
        for n in wave:
            wave_of[n] = wave_idx
    max_child_wave = [-1] * samples
    for c in range(samples):
        wc = wave_of[c]
        for k in range(2):
            p = int(par[c, k])
            if p >= 0 and wc > max_child_wave[p]:
                max_child_wave[p] = wc

    # Ancestor closure of pending_samples: only these parents need their compact ParentHomologues retained.
    needed_parents: set[int] = set()
    stack = list(pending_samples)
    while stack:
        cur = stack.pop()
        for k in range(2):
            p = int(par[cur, k])
            if p >= 0 and p not in needed_parents:
                needed_parents.add(p)
                stack.append(p)

    expire_at: list[list[int]] = [[] for _ in range(len(waves))]
    for p in range(samples):
        if p in needed_parents:
            expire_at[max(wave_of[p], max_child_wave[p])].append(p)

    carry_bp = workspace.read_carry_bp
    parent_states: list[dict[int, ParentHomologues]] = [{} for _ in range(n_solves)]

    for wave_idx, wave in enumerate(waves):
        wave_work = []
        for solve_idx in range(n_solves):
            p_map = parent_states[solve_idx]
            for n in wave:
                is_pending = n in pending_samples
                is_needed_parent = n in needed_parents
                if not is_pending and not is_needed_parent:
                    continue
                p0, p1 = int(par[n, 0]), int(par[n, 1])
                p_states = (p_map[p0] if p0 >= 0 else None, p_map[p1] if p1 >= 0 else None)
                refine_ctx = SwitchRefineContext(
                    site_pos,
                    site_cum_morgans,
                    inputs.genetic_map.distance_morgans,
                    inputs.genetic_map.protected,
                    bin_first,
                    bin_last,
                    bin_de[n],
                    None if carry_bp is None else float(carry_bp[n]),
                    p_states,
                    return_parent_state=is_needed_parent,
                    bin_centers=inputs.painting.bins.centers, bin_cum_morgans=bin_cum,
                    copy_switch_rate=copy_switch_rate,
                    protected_index=protected_index,
                )
                wave_work.append((solve_idx, n, jobs[solve_idx][n], refine_ctx, is_pending, completed))
        if wave_work:
            wave_out = _map_releases(_release_wave_item, wave_work, workspace)
            for solve_idx, n, rel, pstate, is_pending in wave_out:
                if pstate is not None:
                    parent_states[solve_idx][n] = pstate
                if is_pending and completed is None:
                    releases[solve_idx][n] = rel
        for p in expire_at[wave_idx]:
            for solve_idx in range(n_solves):
                parent_states[solve_idx].pop(p, None)

    return tuple(tuple(values) for values in releases)


def _stream_component_releases(
    solves,
    model_views,
    inputs,
    sites,
    breaks,
    uncertainties,
    parameters,
    workspace,
    *,
    bin_edges,
    site_indices,
    panel_columns,
    painting_ties,
    ties,
    withheld,
    tie_cuts,
    theta_m,
    yield_ctx,
    contig_calls,
    contig_und,
    contig_breaks,
    lo: int,
    need_component_memo: bool,
    release_allocate: Callable[..., np.ndarray] | None = None,
    mix_flips: np.ndarray | None = None,
):
    """Stream sample releases, agreement, resets, and meiosis chains in bounded wave sub-batches.

    Eliminates simultaneous retention of ``2N`` ``SampleRelease`` and ``N`` ``AgreedRelease`` records in
    ``phase_contig`` by processing each topological wave in sub-batches capped to ``_RELEASE_STREAM_BUDGET_BYTES``
    and writing agreed calls/flags straight into the caller-owned contig buffers.
    """
    n_solves = len(solves)
    samples = solves[0].N
    n_bins = solves[0].B
    site_bins = sites[0]
    painting = inputs.painting
    set_breaks_out: list[list[tuple[int, ...]]] = [[()] * samples for _ in range(n_solves)]
    set_starts_out: list[np.ndarray] | None = ([np.empty(0, dtype=np.int64)] * samples) if need_component_memo else None
    starts_out: list[tuple[np.ndarray, np.ndarray] | None] = [None] * samples
    chains_dict: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if samples == 0:
        return set_breaks_out, set_starts_out, starts_out, chains_dict, 0, 0

    idx_key = _index_key(lo + site_indices)
    par = solves[0].par
    waves = [sorted(wave) for wave in topological_waves(par)]
    wave_of = [0] * samples
    for wave_idx, wave in enumerate(waves):
        for n in wave:
            wave_of[n] = wave_idx
    max_child_wave = [-1] * samples
    all_parents: set[int] = set()
    for c in range(samples):
        wc = wave_of[c]
        for k in range(2):
            p = int(par[c, k])
            if p >= 0:
                all_parents.add(p)
                if wc > max_child_wave[p]:
                    max_child_wave[p] = wc
    unanchored_parents = {p for p in all_parents if bool(np.all(par[p] < 0))}
    expire_parent_at: list[list[int]] = [[] for _ in range(len(waves))]
    for p in all_parents:
        expire_parent_at[max(wave_of[p], max_child_wave[p])].append(p)

    base_reset = np.zeros(max(0, n_bins), dtype=bool)
    if n_bins > 0:
        base_reset[0] = True
        base_reset[1:] |= np.asarray(theta_m) >= 0.5 - MEIOSIS_RESET_TOLERANCE
    tau_p = float(parameters.phase_posterior)
    support_map: dict[int, tuple[np.ndarray, ...]] = {}
    unanchored_out: dict[int, np.ndarray] = {}
    saved_meta: dict[int, tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]] = {}
    tie_breaks_delta = 0
    withheld_joins_delta = 0

    completed = None
    if workspace.memo is None:
        pending_samples: set[int] = set(range(samples))
    else:
        batch = workspace.release_batch
        if type(batch) is not int or batch <= 0:
            from ...core.errors import InvariantError

            raise InvariantError("phase memo requires a positive release batch size")
        remaining: dict[int, int] = {}
        batch_buf: dict[int, list[list[Any]]] = {}
        pending_samples = set()
        for number, first in enumerate(range(0, samples, batch)):
            end = min(first + batch, samples)
            saved = workspace.memo.lookup((inputs.component, "release", number))
            if saved is None:
                remaining[number] = n_solves * (end - first)
                batch_buf[number] = [[None] * (end - first) for _ in range(n_solves)]
                pending_samples.update(range(first, end))
            else:
                for s_idx in range(first, end):
                    rel0, rel1 = saved[0][s_idx - first], saved[1][s_idx - first]
                    sb0, sb1 = tuple(rel0.set_breaks), tuple(rel1.set_breaks)
                    set_breaks_out[0][s_idx] = sb0
                    set_breaks_out[1][s_idx] = sb1
                    ag = agreement(rel0, rel1, site_bins)
                    contig_calls[s_idx, idx_key] = ag.calls
                    contig_und[s_idx, idx_key] = np.where(ag.undetermined, 3, 0)
                    contig_breaks[s_idx].extend(lo + int(site_indices[i]) - 1 for i in ag.set_starts)
                    if set_starts_out is not None:
                        set_starts_out[s_idx] = ag.set_starts
                    tie_bins = ties[s_idx]
                    joins = set(withheld.get(s_idx, ()))
                    bridged = set(tie_cuts[s_idx]) - set(sb0) - set(sb1)
                    tie_breaks_delta += len(tie_bins) - len(bridged)
                    withheld_joins_delta += len(joins - tie_bins)
                    starts_out[s_idx] = agreed_bin_resets(rel0, rel1, ag, site_bins, n_bins)
                    if s_idx in unanchored_parents:
                        unanchored_out[s_idx] = unanchored_frame_bins(ag, site_bins, n_bins)
                    needs_def = bool(painting.eligible[s_idx]) and (
                        int(par[s_idx, 0]) >= 0 or int(par[s_idx, 1]) >= 0 or tau_p <= 0.0
                    )
                    flip_st = _orientation_flip_starts(ag.set_starts, sb0, sb1, site_bins) if needs_def else None
                    saved_meta[s_idx] = (ag.set_starts if needs_def else None, flip_st, rel0.chain, rel1.chain)
                    del rel0, rel1, ag
                del saved
        if pending_samples:
            guard = Lock()
            evict = workspace.discard_pages
            m_sites = len(site_bins)
            page_size = max(1, int(getattr(mmap, "PAGESIZE", 4096)))
            has_scores = bool(workspace.scores)
            s_bytes = 2 * m_sites * 4 if has_scores else 0
            c_bytes = m_sites * 2
            raw_slot = s_bytes + c_bytes + m_sites
            slot_stride = ((raw_slot + page_size - 1) // page_size) * page_size if raw_slot > 0 else 0
            can_spill = release_allocate is not None and slot_stride > 0
            batch_slabs: dict[int, np.ndarray] = {}

            def completed(solve, sample, value):
                number = sample // batch
                offset = sample - number * batch
                ready = None
                slab = None
                width = 0
                scores_match = (value.scores is not None) if has_scores else (value.scores is None)
                with guard:
                    buf = batch_buf[number]
                    if not can_spill or not scores_match or remaining[number] == 1:
                        buf[solve][offset] = value
                        remaining[number] -= 1
                        if remaining[number] == 0:
                            batch_buf.pop(number)
                            batch_slabs.pop(number, None)
                            remaining.pop(number, None)
                            ready = tuple(tuple(values) for values in buf)
                    else:
                        width = len(buf[0])
                        slab = batch_slabs.get(number)
                        if slab is None:
                            assert release_allocate is not None
                            slab = release_allocate((n_solves * width * slot_stride,), 0, dtype=np.uint8)
                            batch_slabs[number] = slab
                if slab is not None:
                    base = (solve * width + offset) * slot_stride
                    if has_scores:
                        sc_v = slab[base : base + s_bytes].view(np.float32).reshape(2, m_sites)
                        sc_v[...] = value.scores
                    else:
                        sc_v = None
                    ca_v = slab[base + s_bytes : base + s_bytes + c_bytes].view(np.int8).reshape(m_sites, 2)
                    ca_v[...] = value.calls
                    un_v = slab[base + s_bytes + c_bytes : base + raw_slot].view(np.bool_)
                    un_v[...] = value.undetermined
                    if evict is not None:
                        evict(slab[base : base + raw_slot])
                    spilled = SampleRelease(ca_v, un_v, value.set_breaks, sc_v, value.chain)
                    del slab, ca_v, un_v, sc_v
                    with guard:
                        buf = batch_buf[number]
                        buf[solve][offset] = spilled
                        remaining[number] -= 1
                        if remaining[number] == 0:
                            batch_buf.pop(number)
                            batch_slabs.pop(number, None)
                            remaining.pop(number, None)
                            ready = tuple(tuple(values) for values in buf)
                if ready is not None:
                    workspace.memo.save((inputs.component, "release", number), ready)

    needed_parents: set[int] = set()
    expire_at: list[list[int]] = [[] for _ in range(len(waves))]
    parent_states: list[dict[int, ParentHomologues]] = [{} for _ in range(n_solves)]
    rel_ctx = None
    if pending_samples:
        rel_ctx = _prepare_release_context(
            solves, inputs, sites, breaks, uncertainties, parameters, workspace,
            bin_edges=bin_edges, site_indices=site_indices, yield_ctx=yield_ctx, mix_flips=mix_flips,
        )
        stack = list(pending_samples)
        while stack:
            cur = stack.pop()
            for k in range(2):
                p = int(par[cur, k])
                if p >= 0 and p not in needed_parents:
                    needed_parents.add(p)
                    stack.append(p)
        for p in needed_parents:
            expire_at[max(wave_of[p], max_child_wave[p])].append(p)

    carry_bp = workspace.read_carry_bp
    map_work = workspace.map_work or map
    paint_state_probs: tuple[np.ndarray, np.ndarray] | None = None

    def _ensure_paint_state_probs() -> tuple[np.ndarray, np.ndarray]:
        nonlocal paint_state_probs
        if paint_state_probs is None:
            paint_state_probs = _state_allele_probs(painting.states, painting.panel_inference, painting.states.n_states)
        return paint_state_probs

    b_per_site = 11 if workspace.scores else 3
    per_sample_bytes = max(1, 3 * b_per_site * len(site_bins))

    for wave_idx, wave in enumerate(waves):
        pending_wave = [n for n in wave if n in pending_samples or n in needed_parents]
        saved_wave = [n for n in wave if n in saved_meta]
        if pending_wave:
            assert rel_ctx is not None
            bin_de, site_pos, site_cum_morgans, bin_first, bin_last, jobs, copy_switch_rate, protected_index, bin_cum = rel_ctx
            sub_size = max(1, min(len(pending_wave), _RELEASE_STREAM_BUDGET_BYTES // per_sample_bytes))
            for off in range(0, len(pending_wave), sub_size):
                sub = pending_wave[off : off + sub_size]
                wave_work = []
                for solve_idx in range(n_solves):
                    p_map = parent_states[solve_idx]
                    for n in sub:
                        is_pending = n in pending_samples
                        is_needed_parent = n in needed_parents
                        p0, p1 = int(par[n, 0]), int(par[n, 1])
                        p_states = (p_map[p0] if p0 >= 0 else None, p_map[p1] if p1 >= 0 else None)
                        refine_ctx = SwitchRefineContext(
                            site_pos,
                            site_cum_morgans,
                            inputs.genetic_map.distance_morgans,
                            inputs.genetic_map.protected,
                            bin_first,
                            bin_last,
                            bin_de[n],
                            None if carry_bp is None else float(carry_bp[n]),
                            p_states,
                            return_parent_state=is_needed_parent,
                            bin_centers=inputs.painting.bins.centers, bin_cum_morgans=bin_cum,
                            copy_switch_rate=copy_switch_rate,
                            protected_index=protected_index,
                        )
                        wave_work.append((solve_idx, n, jobs[solve_idx][n], refine_ctx, is_pending, completed))
                wave_out = _map_releases(_release_wave_item, wave_work, workspace)
                sub_rel: dict[int, list[Any]] = {}
                for solve_idx, n, rel, pstate, is_pending in wave_out:
                    if pstate is not None:
                        parent_states[solve_idx][n] = pstate
                    if is_pending:
                        sub_rel.setdefault(n, [None] * n_solves)[solve_idx] = rel
                del wave_out, wave_work
                rel = None
                sub_pending = sorted(sub_rel)
                if not sub_pending:
                    continue
                high_sub: dict[int, np.ndarray] = {}
                need_ps = False
                for n in sub_pending:
                    r_pair = sub_rel[n]
                    high_n, sups = _sample_noncopy_high(par[n], (r_pair[0].chain, r_pair[1].chain), support_map, tau_p, n_bins)
                    high_sub[n] = high_n
                    if n in all_parents:
                        support_map[n] = sups
                    if painting.eligible[n] and high_n.any():
                        need_ps = True
                del r_pair
                ps_probs = _ensure_paint_state_probs() if need_ps else None

                def _consume(sample: int):
                    rel0, rel1 = sub_rel[sample]
                    ag = agreement(rel0, rel1, site_bins)
                    if painting.eligible[sample] and high_sub[sample].any():
                        tie_starts = np.searchsorted(site_indices, painting_ties[sample], side="right")
                        withhold_local_phase(
                            ag, high_sub[sample], site_bins, tie_starts,
                            lambda value, s=sample: paint_parity_scores(
                                painting, s, value.calls, value.undetermined, site_bins, panel_columns, ps_probs
                            ),
                        )
                    sb0, sb1 = tuple(rel0.set_breaks), tuple(rel1.set_breaks)
                    st_n = agreed_bin_resets(rel0, rel1, ag, site_bins, n_bins)
                    una_n = unanchored_frame_bins(ag, site_bins, n_bins) if sample in unanchored_parents else None
                    edge_items = []
                    for slot in range(2):
                        p = int(par[sample, slot])
                        if p >= 0:
                            st_p = starts_out[p]
                            assert st_p is not None
                            edge_items.append((
                                (p, sample, slot),
                                _edge_chain_one(
                                    p, slot, rel0.chain, rel1.chain, model_views, par, base_reset,
                                    st_p, st_n, unanchored_out.get(p), tau_p, n_bins,
                                ),
                            ))
                    contig_calls[sample, idx_key] = ag.calls
                    contig_und[sample, idx_key] = np.where(ag.undetermined, 3, 0)
                    contig_breaks[sample].extend(lo + int(site_indices[i]) - 1 for i in ag.set_starts)
                    ss_keep = ag.set_starts if need_component_memo else None
                    tie_bins = ties[sample]
                    joins = set(withheld.get(sample, ()))
                    bridged = set(tie_cuts[sample]) - set(sb0) - set(sb1)
                    return sample, sb0, sb1, st_n, una_n, ss_keep, edge_items, len(tie_bins) - len(bridged), len(joins - tie_bins)

                for sample, sb0, sb1, st_n, una_n, ss_keep, edge_items, dt, dj in map_work(_consume, sub_pending):
                    set_breaks_out[0][sample] = sb0
                    set_breaks_out[1][sample] = sb1
                    if need_component_memo or sample in all_parents:
                        starts_out[sample] = st_n
                    if una_n is not None:
                        unanchored_out[sample] = una_n
                    if set_starts_out is not None and ss_keep is not None:
                        set_starts_out[sample] = ss_keep
                    for key_e, val_e in edge_items:
                        chains_dict[key_e] = val_e
                    tie_breaks_delta += dt
                    withheld_joins_delta += dj
                sub_rel.clear()
                del sub_rel, high_sub, _consume

        for n in saved_wave:
            ss_n, flip_st_n, ch0, ch1 = saved_meta.pop(n)
            high_n, sups = _sample_noncopy_high(par[n], (ch0, ch1), support_map, tau_p, n_bins)
            if n in all_parents:
                support_map[n] = sups
            if flip_st_n is not None and high_n.any():
                assert ss_n is not None
                ps_probs = _ensure_paint_state_probs()
                calls_s = np.asarray(contig_calls[n, idx_key], dtype=np.int8)
                und_s = np.ascontiguousarray(contig_und[n, idx_key] != 0, dtype=bool)
                ag_tmp = AgreedRelease(calls_s, und_s, ss_n, None)
                tie_starts = np.searchsorted(site_indices, painting_ties[n], side="right")
                withhold_local_phase(
                    ag_tmp, high_n, site_bins, tie_starts,
                    lambda value, s=n: paint_parity_scores(
                        painting, s, value.calls, value.undetermined, site_bins, panel_columns, ps_probs
                    ),
                )
                contig_und[n, idx_key] = np.where(und_s, 3, 0)
                starts_out[n] = _agreed_bin_resets_from_flips(
                    set_breaks_out[0][n], set_breaks_out[1][n], calls_s, und_s, flip_st_n, site_bins, n_bins
                )
                if n in unanchored_parents:
                    unanchored_out[n] = unanchored_frame_bins(ag_tmp, site_bins, n_bins)
                del calls_s, und_s, ag_tmp
            st_n = starts_out[n]
            assert st_n is not None
            for slot in range(2):
                p = int(par[n, slot])
                if p >= 0:
                    st_p = starts_out[p]
                    assert st_p is not None
                    chains_dict[(p, n, slot)] = _edge_chain_one(
                        p, slot, ch0, ch1, model_views, par, base_reset,
                        st_p, st_n, unanchored_out.get(p), tau_p, n_bins,
                    )
            if not need_component_memo and n not in all_parents:
                starts_out[n] = None
            del ch0, ch1, ss_n, flip_st_n

        if pending_samples:
            for p in expire_at[wave_idx]:
                for solve_idx in range(n_solves):
                    parent_states[solve_idx].pop(p, None)
        for p in expire_parent_at[wave_idx]:
            support_map.pop(p, None)
            unanchored_out.pop(p, None)
            if not need_component_memo:
                starts_out[p] = None

    return set_breaks_out, set_starts_out, starts_out, chains_dict, tie_breaks_delta, withheld_joins_delta


def _map_releases(function, work, workspace):
    """One shared map for all pending releases, preserving elastic interval authority."""
    if workspace.concurrent_releases is not None:
        return workspace.concurrent_releases([partial(function, arguments) for arguments in work])
    if workspace.map_work is not None:
        return workspace.map_work(function, work)
    return [function(arguments) for arguments in work]


def _release_law(cohort, sample, left, right):
    return dosage_frequencies(gather_laws(cohort, slice(left, right), slice(sample, sample + 1))[0])


def _release_arguments(
    model, inputs, sites, breaks, uncertainty, parameters, workspace, *, eps_release, yield_ctx=None,
    mix_flips: np.ndarray | None = None,
):
    """Every sample's release inputs from one fixed solve, in run order."""
    site_bins, alleles, site_gl, site_cohort = sites
    break_bins, tie_cuts = breaks
    # A28-10: avoid duplicating full [S, m] alleles + flips upfront in windowed=True mode (saves ~280 MB at K=30);
    # release._site_posteriors slices contiguous RELEASE_WINDOW tiles on demand and immediately frees them.
    values = []
    for sample in range(model.N):
        context = ReleaseInputs(
            parameters,
            site_bins,
            alleles,
            site_gl[sample],
            partial(_release_law, site_cohort, sample),
            break_bins[sample],
            tie_cuts[sample],
            uncertainty.evidence,
            uncertainty.flips,
            uncertainty.logit_prior,
            inputs.painting.robustness_epsilon,
            bool(inputs.observations.excluded[sample]),
            workspace.windowed,
            workspace.scores,
            True,
            shared_windows=None,
            allele_misread=inputs.painting.allele_misread,
            release_epsilon=eps_release,
            yield_ctx=yield_ctx,
            founder_weight=(1.0 if inputs.observations.founder_weights is None
                            else float(inputs.observations.founder_weights[sample])),
            mix_flips=mix_flips,
        )
        values.append((model, sample, context))
    return values


def _is_slim_component_state(state: PhaseComponentState, *, need_scores: bool = False) -> bool:
    """True when a memoized component state carries ``phase_contig``'s truncated ``SampleRelease`` shells."""
    result = state.result
    if not result.releases or not result.releases[0]:
        return False
    n_sites = len(result.site_indices)
    for per_solve in result.releases:
        for rel in per_solve:
            if rel.calls.shape[0] != n_sites or rel.undetermined.shape[0] != n_sites or rel.chain is None:
                return True
            if need_scores and rel.scores is None:
                return True
    if need_scores and any(ag.scores is None for ag in result.agreed):
        return True
    return False


def phase_component(
    inputs: PhaseComponentInputs,
    parameters: PhaseParameters,
    workspace: PhaseWorkspace | None = None,
) -> PhaseComponentState:
    """Solve and release one painted component with at least one bin (FP01-FP21).

    Inputs and output axes are documented in contracts.phase. Inputs are borrowed
    and never mutated; solver work arrays and outputs are newly allocated. Empty
    unpainted components are outside this component task. Errors from invalid
    evidence/parameters propagate to the task boundary. No randomness is used.
    """
    workspace = PhaseWorkspace() if workspace is None else workspace
    if workspace.memo is None:
        return _phase_component(inputs, parameters, workspace)
    unit = (inputs.component, "component")
    saved = workspace.memo.lookup(unit)
    if saved is not None and not _is_slim_component_state(saved, need_scores=workspace.scores):
        return saved
    value = _phase_component(inputs, parameters, workspace)
    if saved is None:
        workspace.memo.save(unit, value)
    return value


def _phase_component(inputs, parameters, workspace):
    return _phase_component_with_ties(inputs, parameters, workspace)[0]


def _phase_component_with_ties(
    inputs,
    parameters,
    workspace,
    *,
    keep_emissions: bool = True,
    emission_dtype: Any = np.float64,
    emission_allocate: Callable[..., np.ndarray] | None = None,
    stream_sink: tuple[np.ndarray, np.ndarray, list[list[int]], int, bool] | None = None,
):
    rates = edge_rates(inputs.painting, inputs.genetic_map, parameters)

    def solve():
        emissions = component_emissions(
            inputs, windowed=workspace.windowed, corrected_rows=workspace.corrected_rows,
            map_work=workspace.map_work, read_carry_bp=workspace.read_carry_bp, dtype=emission_dtype,
            allocate=emission_allocate,
        )
        if workspace.apply_read_state is not None:
            workspace.apply_read_state(inputs.component, emissions)
        return _solve_models(inputs, parameters, emissions, rates, workspace.map_work, workspace.concurrent)

    if workspace.memo is None:
        models, parents = solve()
    else:
        models, parents = workspace.memo((inputs.component, "solve"), solve)
    # A28-10: phase_contig never reads state.emissions; omit the [N, S, S, B] tensor there so models and E can be
    # freed immediately after _sample_releases (saves 7.7-22 GiB at K=30).
    emissions = models[0].E if keep_emissions else np.empty((0, 0, 0, 0), dtype=np.float64)
    model, mirror = models
    bin_edges = component_bin_edges(inputs.painting, inputs.refit.positions)
    map_work = workspace.map_work or map
    painting = inputs.painting
    # Guarded abstention gaps read the decoded classes where both solves support the flanks' orientation (FP11).
    painting_ties = tie_boundaries(
        (painting,), inputs.observations.positions, range(model.N), map_work=map_work, solves=(model.X, mirror.X)
    )
    ties = tie_break_bins((painting,), inputs.observations.positions, parents, bin_edges, boundaries=painting_ties)
    junctions, withheld, pairing, break_bins, tie_cuts = _forced_breaks(
        inputs, models, parents, bin_edges, painting_ties, ties=ties, theta_m=rates.theta_m
    )
    site_indices, site_bins, site_alleles, panel_columns, site_mix_flips = _release_sites_with_mix(
        inputs, bin_edges, model.B
    )
    if workspace.prepare_likelihoods is None:
        raw_gl = (
            inputs.observations.likelihoods[:, site_indices]
            if isinstance(inputs.observations.likelihoods, np.ndarray)
            else gather_likelihoods(inputs.observations.likelihoods, site_indices)
        )
        site_gl = np.ascontiguousarray(raw_gl, dtype=np.float32)
    else:
        site_gl = workspace.prepare_likelihoods(inputs.observations, site_indices, site_bins)
    # The released sites' cohort genotype frequencies: the outlier law of the release's site model (A12).
    site_cohort = CohortColumns(inputs.observations.loo_frequencies, site_indices)
    yield_ctx = (
        None
        if workspace.prepare_yield is None
        else workspace.prepare_yield(inputs.component, inputs.observations, site_indices, panel_columns)
    )
    # Each solve's fixed evidence chunks run concurrently; chunk boundaries, not the worker count, fix the sums.
    chunks = workspace.map_work
    uncertainty = tuple(
        _uncertainty(
            solved,
            inputs,
            site_bins,
            site_alleles,
            site_gl,
            site_cohort,
            map_work=chunks,
            yield_ctx=yield_ctx,
            prior_bounds=parameters.prior_bounds,
            mix_flips=site_mix_flips,
        )
        for solved in models
    )
    n_samples_m, n_bins_m = model.N, model.B
    solves_out = cast(
        tuple[PhaseSolve, PhaseSolve],
        tuple(
            PhaseSolve(
                solved.X,
                solved.V,
                tuple(solved.history),
                solved.settled,
                tuple(solved.pairings),
                tuple(solved.pairing_moves),
            )
            for solved in models
        ),
    )
    model_views = cast(
        tuple[Any, Any],
        tuple(SimpleNamespace(N=m.N, B=m.B, X=m.X, par=m.par, order=m.order) for m in models),
    )
    if stream_sink is not None:
        contig_calls, contig_und, contig_breaks, lo, need_component_memo = stream_sink
        set_breaks_out, set_starts_out, starts_out, chains, tie_delta, withheld_delta = _stream_component_releases(
            models,
            model_views,
            inputs,
            (site_bins, site_alleles, site_gl, site_cohort),
            (break_bins, tie_cuts),
            uncertainty,
            parameters,
            workspace,
            bin_edges=bin_edges,
            site_indices=site_indices,
            panel_columns=panel_columns,
            painting_ties=painting_ties,
            ties=ties,
            withheld=withheld,
            tie_cuts=tie_cuts,
            theta_m=rates.theta_m,
            yield_ctx=yield_ctx,
            contig_calls=contig_calls,
            contig_und=contig_und,
            contig_breaks=contig_breaks,
            lo=lo,
            need_component_memo=need_component_memo,
            release_allocate=emission_allocate,
            mix_flips=site_mix_flips,
        )
        del site_gl, site_cohort, yield_ctx
        if not keep_emissions:
            del models, model, mirror
        chains_tuple = tuple(
            MeiosisChain(*chains[(int(p), int(c), int(k))])
            for p, c, k in zip(inputs.pedigree.parents, inputs.pedigree.children, inputs.pedigree.slots, strict=False)
        )
        if need_component_memo:
            assert set_starts_out is not None
            idx_key = _index_key(lo + site_indices)
            empty_calls = np.empty((0, 2), dtype=np.int8)
            empty_und = np.empty(0, dtype=bool)
            # phase_contig resume reads only set_breaks from saved component releases; omit per-site release arrays.
            slim_releases = cast(
                tuple[tuple[SampleRelease, ...], tuple[SampleRelease, ...]],
                tuple(
                    tuple(SampleRelease(empty_calls, empty_und, set_breaks_out[s][n], None, None) for n in range(n_samples_m))
                    for s in range(2)
                ),
            )
            m_comp = len(site_indices)
            evict = workspace.discard_pages
            if emission_allocate is not None and n_samples_m > 0 and m_comp > 0:
                reuse_calls = (
                    isinstance(idx_key, slice)
                    and isinstance(contig_calls, np.ndarray)
                    and contig_calls.dtype == np.int8
                    and contig_calls.flags.c_contiguous
                )
                ag_calls = None if reuse_calls else emission_allocate((n_samples_m, m_comp, 2), 0, dtype=np.int8)
                ag_und = emission_allocate((n_samples_m, m_comp), False, dtype=bool)
                agreed_list: list[AgreedRelease] = []
                for n in range(n_samples_m):
                    if ag_calls is None:
                        c_row = contig_calls[n, idx_key]
                    else:
                        ag_calls[n] = contig_calls[n, idx_key]
                        if evict is not None:
                            evict(ag_calls[n])
                        c_row = ag_calls[n]
                    np.not_equal(contig_und[n, idx_key], 0, out=ag_und[n])
                    if evict is not None:
                        evict(ag_und[n])
                    agreed_list.append(AgreedRelease(c_row, ag_und[n], set_starts_out[n], None))
                agreed_memo = tuple(agreed_list)
            else:
                agreed_memo = tuple(
                    AgreedRelease(
                        np.ascontiguousarray(np.asarray(contig_calls[n, idx_key]), dtype=np.int8),
                        np.ascontiguousarray(contig_und[n, idx_key] != 0, dtype=bool),
                        set_starts_out[n],
                        None,
                    )
                    for n in range(n_samples_m)
                )
            starts_memo = cast(tuple[tuple[np.ndarray, np.ndarray], ...], tuple(starts_out))
            result = PhaseComponentResult(
                solves_out, site_indices, site_bins, site_alleles, uncertainty, slim_releases, agreed_memo, chains_tuple
            )
        else:
            del uncertainty
            starts_memo = ()
            result = PhaseComponentResult(
                solves_out,
                site_indices,
                site_bins,
                np.empty((0, 0), dtype=np.int8),
                cast(Any, ()),
                ((), ()),
                (),
                chains_tuple,
            )
        state = PhaseComponentState(
            emissions,
            rates,
            parents,
            tuple(tuple(j) for j in junctions),
            {n: tuple(v) for n, v in withheld.items()},
            {n: tuple(sorted(v)) for n, v in pairing.items()},
            break_bins,
            tie_cuts,
            starts_memo,
            result,
        )
        return state, (tie_delta, withheld_delta)

    releases = _sample_releases(
        models,
        inputs,
        (site_bins, site_alleles, site_gl, site_cohort),
        (break_bins, tie_cuts),
        uncertainty,
        parameters,
        workspace,
        bin_edges=bin_edges,
        site_indices=site_indices,
        yield_ctx=yield_ctx,
        mix_flips=site_mix_flips,
    )
    del site_gl, site_cohort, yield_ctx
    if not keep_emissions:
        del models, model, mirror
    high = noncopy_weight(noncopy_support(model_views, releases, map_work=map_work), parameters.phase_posterior)
    # Each painting state's continuous allele probabilities on the original painting panel (paint_parity_scores, D10-25).
    paint_state_probs = _state_allele_probs(painting.states, painting.panel_inference, painting.states.n_states)

    def agree_sample(sample):
        agreed = agreement(releases[0][sample], releases[1][sample], site_bins)
        if painting.eligible[sample] and high[sample].any():
            tie_starts = np.searchsorted(site_indices, painting_ties[sample], side="right")
            withhold_local_phase(
                agreed, high[sample], site_bins, tie_starts,
                lambda value: paint_parity_scores(
                    painting, sample, value.calls, value.undetermined, site_bins, panel_columns, paint_state_probs
                ),
            )
        return agreed

    # Samples' agreements and local masks are independent after the origin scan.
    agreed = tuple(map_work(agree_sample, range(n_samples_m)))
    starts = tuple(
        map_work(
            lambda sample: agreed_bin_resets(releases[0][sample], releases[1][sample], agreed[sample], site_bins, n_bins_m),
            range(n_samples_m),
        )
    )
    unanchored = tuple(unanchored_frame_bins(a, site_bins, n_bins_m) for a in agreed)
    chains = edge_chains(
        model_views[0],
        model_views[1],
        [value.chain for value in releases[0]],
        [value.chain for value in releases[1]],
        rates.theta_m,
        starts,
        parameters.phase_posterior,
        unanchored=unanchored,
        map_work=workspace.map_work or map,
    )
    result = PhaseComponentResult(
        solves_out,
        site_indices,
        site_bins,
        site_alleles,
        uncertainty,
        cast(
            tuple[tuple[SampleRelease, ...], tuple[SampleRelease, ...]],
            tuple(tuple(per_solve) for per_solve in releases),
        ),
        agreed,
        tuple(
            MeiosisChain(*chains[(int(p), int(c), int(k))])
            for p, c, k in zip(inputs.pedigree.parents, inputs.pedigree.children, inputs.pedigree.slots, strict=False)
        ),
    )
    state = PhaseComponentState(
        emissions,
        rates,
        parents,
        tuple(tuple(j) for j in junctions),
        {n: tuple(v) for n, v in withheld.items()},
        {n: tuple(sorted(v)) for n, v in pairing.items()},
        break_bins,
        tie_cuts,
        starts,
        result,
    )
    return state, ties


def phase_contig(
    contig: str,
    sample_ids: tuple[str, ...],
    positions: np.ndarray,
    inputs: tuple[PhaseComponentInputs, ...],
    parameters: PhaseParameters,
    edges: ParentEdges,
    workspace: PhaseWorkspace | None = None,
    *,
    allocate: Callable[..., np.ndarray] | None = None,
) -> PhasedSamples:
    """Assemble every component in order into one complete PhasedSamples (FP22-FP24).

    Empty paintings keep their fallback geometry and chain columns. The optional
    allocation capability owns buffers only; it cannot choose model or reduction
    order. Inputs already passed the canonical stage boundary. No I/O occurs here.
    """
    from ...contracts.phase import MirroredSolveDiagnostics, PairingDiagnostics, PhaseDiagnostics, PhasedSamples
    from ...core.errors import InvariantError
    from .diagnostics import phase_set_count, solve_diagnostics
    from .painting_inputs import coverage

    workspace = PhaseWorkspace() if workspace is None else workspace
    user_allocate = allocate
    allocate = np.full if allocate is None else allocate
    comp_ws = replace(workspace, scores=False) if workspace.scores else workspace
    n, length = len(sample_ids), len(positions)
    calls = allocate((n, length, 2), -1, dtype=np.int8)
    undetermined = allocate((n, length), 0, dtype=np.int8)
    component_ids = np.full(length, -1, dtype=np.int32)
    breaks: list[list[int]] = [[] for _ in range(n)]
    all_edges, all_centers, histories, settled, candidates = [], [], [], [], []
    objectives: list[tuple[float, ...]] = []
    mirrored: list[MirroredSolveDiagnostics | None] = []
    pairing_rows: list[PairingDiagnostics | None] = []
    chain_parts = []
    withheld_joins = tie_breaks = 0
    for index, component in enumerate(inputs):
        if component.contig != contig or component.component != index:
            raise InvariantError("phase component order differs from the contig boundary")
        painted, source = component.painting, component.refit.positions
        bin_edges = component_bin_edges(painted, source)
        all_edges.append(bin_edges)
        all_centers.append(
            np.asarray(painted.bins.centers, dtype=np.float64)
            if len(painted.bins.edges) > 1
            else (bin_edges[:-1] + bin_edges[1:]) / 2.0
        )
        lo = int(np.searchsorted(positions, source[0], side="left"))
        hi = int(np.searchsorted(positions, source[-1], side="right"))
        if not np.array_equal(positions[lo:hi], component.observations.positions):
            raise InvariantError("phase component evidence sites differ from the contig span")
        component_ids[lo:hi] = index
        if len(painted.bins.edges) <= 1:
            histories.append(0)
            settled.append(True)
            objectives.append(())
            candidates.append(0)
            mirrored.append(None)
            pairing_rows.append(None)
            continue
        streamed_counts: tuple[int, int] | None = None
        ties = None
        if workspace.memo is None:
            state, streamed_counts = _phase_component_with_ties(
                component,
                parameters,
                comp_ws,
                keep_emissions=False,
                emission_dtype=np.float32,
                emission_allocate=user_allocate,
                stream_sink=(calls, undetermined, breaks, lo, False),
            )
        else:
            saved = workspace.memo.lookup((component.component, "component"))
            if saved is not None:
                state = saved
                positions_local = component.observations.positions
                painting_ties = tie_boundaries(
                    (painted,),
                    positions_local,
                    range(n),
                    map_work=workspace.map_work or map,
                    solves=tuple(solve.X for solve in state.result.solves),
                )
                ties = tie_break_bins((painted,), positions_local, state.parents, bin_edges, boundaries=painting_ties)
            else:
                skip_last = bool(getattr(workspace.memo, "_skip_final_component", False)) or bool(
                    getattr(workspace.memo, "_skip_last_component", False)
                )
                need_comp_memo = not (skip_last and index == len(inputs) - 1)
                state, streamed_counts = _phase_component_with_ties(
                    component,
                    parameters,
                    comp_ws,
                    keep_emissions=False,
                    emission_dtype=np.float32,
                    emission_allocate=user_allocate,
                    stream_sink=(calls, undetermined, breaks, lo, need_comp_memo),
                )
                if need_comp_memo:
                    workspace.memo.save((component.component, "component"), state)
        first, second = state.result.solves
        histories.append(len(first.history) - 1)
        settled.append(first.settled and second.settled)
        objectives.append(first.history)
        candidates.append(len({j[1:] for js in state.junctions for j in js}))
        mirror_row, pairing_row = solve_diagnostics(state, parameters)
        mirrored.append(mirror_row)
        pairing_rows.append(pairing_row)
        if streamed_counts is not None:
            tie_breaks += streamed_counts[0]
            withheld_joins += streamed_counts[1]
        else:
            assert ties is not None
            idx_key = _index_key(lo + state.result.site_indices)

            def write_sample(sample, state=state, ties=ties, idx_key=idx_key, lo=lo):
                agreed = state.result.agreed[sample]
                tie_bins = ties[sample]
                joins = set(state.withheld.get(sample, ()))
                a, b = state.result.releases[0][sample], state.result.releases[1][sample]
                bridged_ties = set(state.tie_cuts[sample]) - set(a.set_breaks) - set(b.set_breaks)
                calls[sample, idx_key] = agreed.calls
                undetermined[sample, idx_key] = np.where(agreed.undetermined, 3, 0)
                breaks[sample].extend(lo + int(state.result.site_indices[i]) - 1 for i in agreed.set_starts)
                return len(tie_bins) - len(bridged_ties), len(joins - tie_bins)

            for sample_ties, sample_joins in (workspace.map_work or map)(write_sample, range(n)):
                tie_breaks += sample_ties
                withheld_joins += sample_joins
            del write_sample
        chain_parts.append((index, state.result.chains))
        del state, ties
    clear_cal_ref = getattr(workspace.calibration_reference, "clear", None)
    if callable(clear_cal_ref):
        clear_cal_ref()
    sizes = np.asarray([len(e) - 1 for e in all_edges], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    chain_source = allocate((len(edges.parents), int(offsets[-1])), -1, dtype=np.int8)
    chain_support = allocate(chain_source.shape, 0, dtype=np.float32)
    chain_reset = allocate(chain_source.shape, False, dtype=bool)
    chain_reset[:, offsets[:-1][sizes > 0]] = True
    for index, chains in chain_parts:
        left, right = offsets[index : index + 2]
        for row, chain in enumerate(chains):
            chain_source[row, left:right] = chain.source
            chain_support[row, left:right] = chain.support
            chain_reset[row, left:right] = chain.reset
    def sample_counts(sample):
        row = calls[sample]
        het = (row[:, 0] >= 0) & (row[:, 1] >= 0) & (row[:, 0] != row[:, 1])
        und = het & (undetermined[sample] > 0)
        phased = het & ~und
        return (
            int(np.sum(row >= 0)), int(np.sum(phased)), int(np.sum(und)),
            phase_set_count(phased[None, :], component_ids, [breaks[sample]]),
        )

    called = phased = unphased = sets = 0
    for c, p, u, count in (workspace.map_work or map)(sample_counts, range(n)):
        called += c
        phased += p
        unphased += u
        sets += count
    cover, cover_offsets = coverage(tuple(c.painting for c in inputs), positions, n)
    diagnostics = PhaseDiagnostics(
        tuple(histories),
        tuple(settled),
        tuple(objectives),
        tuple(candidates),
        withheld_joins,
        tie_breaks,
        called,
        phased,
        unphased,
        sets,
        tuple(mirrored),
        tuple(pairing_rows),
    )
    return PhasedSamples(
        contig,
        sample_ids,
        positions,
        component_ids,
        np.concatenate(all_edges).astype(np.int64) if all_edges else np.zeros(0, dtype=np.int64),
        np.r_[0, np.cumsum([len(e) for e in all_edges])].astype(np.int64),
        np.concatenate(all_centers).astype(np.float64) if all_centers else np.zeros(0),
        calls,
        cover,
        cover_offsets,
        edges.identity,
        undetermined,
        np.asarray([b for sample in breaks for b in sorted(set(sample))], dtype=np.int64),
        np.r_[0, np.cumsum([len(set(sample)) for sample in breaks])].astype(np.int64),
        chain_source,
        chain_support,
        chain_reset,
        diagnostics=diagnostics,
    )
