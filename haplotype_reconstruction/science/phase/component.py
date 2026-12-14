"""Compose a single family-phase component through both solves and their release.

Owns the FP01-FP21 transition sequence; must not read files, clocks, environment,
choose a worker count, or alter search budgets. Method: docs/methods/family_phase.md.
Declared phase -> painting dependency: binned_emissions, design_effect, gather_sites,
unpack_emissions and state_alt_probabilities, through science.painting.api.
The two solves retain their distinct search orders; the release is asymmetric in
orientation and uses the default solve's calls wherever both solves agree.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import math
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast

import numpy as np

from ...contracts.likelihoods import gather_likelihoods
from ...contracts.phase import (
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
    mix_window,
    state_alt_probabilities,
    unpack_emissions,
)
from .agreement import (
    agreed_bin_resets,
    agreement,
    edge_chains,
    high_noncopy,
    unanchored_frame_bins,
    withhold_local_phase,
)
from .allele_evidence import allele_evidence, allele_prior, flip_probabilities
from .inputs import _state_alleles, edge_rates
from .junctions import JunctionInputs, junction_candidates, withheld_joins
from .model import LabelModel
from .painting_inputs import component_bin_edges, paint_parity, tie_boundaries, tie_break_bins
from .parameters import CAL_REF_RATE_FLOOR, SITE_WINDOW, PhaseParameters
from .release import (
    ReleaseInputs,
    compute_parent_state_only,
    release_sample_with_refine,
    shared_windows,
)
from .switch_refine import (
    CalibrationReference,
    ParentHomologues,
    SwitchRefineContext,
    component_site_morgans,
    interior_bin_mask,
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
            out[n : n + 1, first:last] = design_effect(gl, observed, starts[first:last] - left, corr, local_win)

    for _ in (map_work or map)(fill, range(samples)):
        pass
    return out


def component_emissions(
    inputs: PhaseComponentInputs, *, recompute: bool = False, windowed: bool = False,
    corrected_rows: tuple[int, ...] = (), map_work=None,
) -> np.ndarray:
    """Return float64[N,S,S,M] tempered emissions; mutate no input (FP01).

    The packed cache uses the original likelihoods. Refresh corrected rows using their new likelihoods and
    informative-site design weights at painting's confidence strength. Without the cache (or with recompute),
    recompute all rows. Resident: all samples and sites at once. Windowed: one sample
    at a time, in runs of complete reference windows spanning at most SITE_WINDOW sites (a reference window
    longer than that is read whole), so only one sample's window of evidence is ever copied. Every bin's emission
    and design effect depend only on that sample's sites in its reference window, so both routes give the same values.
    """
    painted = inputs.painting
    samples = len(inputs.observations.sample_ids)
    states = painted.states.n_states
    cached = None
    if painted.packed_emissions is not None and not recompute:
        cached = unpack_emissions(painted.packed_emissions, states)
        if not corrected_rows:
            return cached.reshape(samples, states, states, -1)
    selected = np.searchsorted(inputs.observations.positions, painted.states.positions)
    probabilities = state_alt_probabilities(painted.states.named_alleles)
    if cached is not None:
        _fill_windowed_emissions(inputs, selected, probabilities, corrected_rows, cached, map_work)
        return cached.reshape(samples, states, states, -1)
    if windowed:
        emissions = np.empty((samples, states**2, len(painted.bins.starts)), dtype=np.float64)
        _fill_windowed_emissions(inputs, selected, probabilities, range(samples), emissions, map_work)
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
    emissions /= design_effect(
        gl,
        observed,
        painted.bins.starts,
        painted.transitions.site_correlation,
        np.asarray(painted.window_index, dtype=np.int64),
    )[:, None, :]
    return emissions.reshape(samples, states, states, -1)


def _fill_windowed_emissions(
    inputs: PhaseComponentInputs, selected: np.ndarray, probabilities: np.ndarray,
    rows: tuple[int, ...] | range, emissions: np.ndarray, map_work,
) -> None:
    """Fill selected rows, one sample and one run of complete reference windows at a time."""
    painted = inputs.painting
    starts, stops = painted.bins.starts, painted.bins.stops
    background = painted.states.background_frequency
    chunks = _window_chunks(painted.window_index, starts, stops, SITE_WINDOW)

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
            raw /= design_effect(
                gl, observed, starts[first:last] - left, painted.transitions.site_correlation, local_win
            )[
                :, None, :
            ]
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


def _forced_breaks(inputs, models, parents, bin_edges, painting_ties, *, ties=None):
    """Union junctions, parental-pairing ambiguity and painting ties; only isolated ties may bridge (FP10-FP12)."""
    model, mirror = models
    bins = inputs.painting.bins
    bin_dm = np.asarray(inputs.genetic_map.distance_morgans, dtype=np.float64)
    bin_centers = np.asarray(bins.centers, dtype=np.float64)
    bin_sites = np.asarray(bins.stops - bins.starts, dtype=np.int64)
    final = [
        JunctionInputs(m.X, m.V, m.E, m.par, m.config, bin_dm, bin_centers, bin_sites)
        for m in models
    ]
    junctions = [junction_candidates(state) for state in final]
    withheld = withheld_joins(final[0], junctions[0])
    for sample, bins in withheld_joins(final[1], junctions[1]).items():
        withheld[sample] = sorted(set(withheld.get(sample, ())) | set(bins))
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
):
    """Allele uncertainty with fixed chunk and carrier addition order (FP14).

    ``map_work`` runs the fixed chunks concurrently.
    """
    epsilon = inputs.painting.robustness_epsilon
    excluded = inputs.observations.excluded
    evidence = allele_evidence(
        model.X, site_bins, site_alleles, site_gl, excluded, epsilon, site_cohort,
        map_work=map_work, allele_misread=inputs.painting.allele_misread, yield_ctx=yield_ctx,
    )
    prior = allele_prior(inputs.refit.prior_ones, inputs.refit.prior_called, prior_bounds=prior_bounds)
    return AlleleUncertainty(evidence, flip_probabilities(evidence, site_alleles, prior), prior)


def _component_copy_switch_rate(transitions, bin_distance_morgans: np.ndarray) -> float:
    """Copying-process reset rate (Morgan^-1) from painting's switch_rate, else median -log1p(-reset)/d_m, fallback 1.0."""
    rate = float(getattr(transitions, "switch_rate", 0.0))
    if math.isfinite(rate) and rate > 0.0:
        return rate
    reset = np.asarray(transitions.reset, dtype=np.float64)
    dm = np.asarray(bin_distance_morgans, dtype=np.float64)
    n = min(len(reset), len(dm))
    if n > 0:
        r = reset[:n]
        d = dm[:n]
        valid = np.isfinite(r) & np.isfinite(d) & (d > 0.0) & (r > 0.0) & (r < 1.0)
        if np.any(valid):
            est = float(np.median(-np.log1p(-r[valid]) / d[valid]))
            if math.isfinite(est) and est > 0.0:
                return est
    return 1.0


def _resolve_calibration_reference(source: Any) -> CalibrationReference | None:
    if source is None:
        return None
    value = source() if callable(source) else source
    if value is None:
        return None
    if isinstance(value, CalibrationReference):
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


def _sample_releases(
    solves, inputs, sites, breaks, uncertainties, parameters, workspace, *, bin_edges, site_indices, yield_ctx=None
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
        from threading import Lock

        remaining: dict[int, int] = {}
        pending_samples = set()
        for number, first in enumerate(range(0, samples, batch)):
            end = min(first + batch, samples)
            saved = workspace.memo.lookup((inputs.component, "release", number))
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
            if ready is not None:
                workspace.memo.save((inputs.component, "release", number), ready)

    # Interior departure rate from painting's saved cal_ref[sw >= 2] (no-op fallback to saved eps if absent)
    saved_eps = float(inputs.painting.robustness_epsilon)
    eps_release = saved_eps
    if workspace.calibration_reference is not None and saved_eps > CAL_REF_RATE_FLOOR and len(inputs.observations.positions) > 0:
        cal_ref = _resolve_calibration_reference(workspace.calibration_reference)
        if cal_ref is not None:
            bin_sites = np.asarray(inputs.painting.bins.stops - inputs.painting.bins.starts, dtype=np.int64)
            interior = interior_bin_mask(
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
    B = solves[0].B
    bin_de = component_bin_design_effect(inputs, windowed=workspace.windowed, map_work=workspace.map_work)
    site_pos = np.ascontiguousarray(inputs.observations.positions[site_indices], dtype=np.int64)
    if inputs.genetic_map.site_cum_morgans is not None:
        raw_site_m = np.asarray(inputs.genetic_map.site_cum_morgans, dtype=np.float64)
        if raw_site_m.ndim != 1 or len(raw_site_m) != len(inputs.observations.positions):
            from ...core.errors import InvariantError

            raise InvariantError("PhaseMap.site_cum_morgans length differs from observations.positions")
        site_cum_morgans = np.ascontiguousarray(raw_site_m[site_indices], dtype=np.float64)
    else:
        site_cum_morgans = component_site_morgans(
            site_pos, inputs.painting.bins.centers, inputs.genetic_map.distance_morgans
        )
    bin_first = np.searchsorted(site_bins, np.arange(B), side="left").astype(np.int64)
    bin_last = np.searchsorted(site_bins, np.arange(B), side="right").astype(np.int64)

    jobs = [
        _release_arguments(
            solved, inputs, sites, breaks, uncertainty, parameters, workspace,
            eps_release=eps_release, yield_ctx=yield_ctx,
        )
        for solved, uncertainty in zip(solves, uncertainties, strict=True)
    ]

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

    carry_bp = workspace.read_carry_bp
    copy_switch_rate = _component_copy_switch_rate(inputs.painting.transitions, inputs.genetic_map.distance_morgans)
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
                    bin_centers=inputs.painting.bins.centers,
                    copy_switch_rate=copy_switch_rate,
                )
                wave_work.append((solve_idx, n, jobs[solve_idx][n], refine_ctx, is_pending, completed))
        if wave_work:
            wave_out = _map_releases(_release_wave_item, wave_work, workspace)
            for solve_idx, n, rel, pstate, is_pending in wave_out:
                if pstate is not None:
                    parent_states[solve_idx][n] = pstate
                if is_pending and completed is None:
                    releases[solve_idx][n] = rel
        for p in list(parent_states[0].keys()):
            if max_child_wave[p] <= wave_idx:
                for solve_idx in range(n_solves):
                    parent_states[solve_idx].pop(p, None)

    return tuple(tuple(values) for values in releases)


def _map_releases(function, work, workspace):
    """One shared map for all pending releases, preserving elastic interval authority."""
    if workspace.concurrent_releases is not None:
        return workspace.concurrent_releases([partial(function, arguments) for arguments in work])
    if workspace.map_work is not None:
        return workspace.map_work(function, work)
    return [function(arguments) for arguments in work]


def _release_law(cohort, sample, left, right):
    return dosage_frequencies(gather_laws(cohort, slice(left, right), slice(sample, sample + 1))[0])


def _release_arguments(model, inputs, sites, breaks, uncertainty, parameters, workspace, *, eps_release, yield_ctx=None):
    """Every sample's release inputs from one fixed solve, in run order."""
    site_bins, alleles, site_gl, site_cohort = sites
    break_bins, tie_cuts = breaks
    # The solve's window copies of its alleles and flips, made once and shared by all its samples.
    shared = shared_windows(site_bins, alleles, uncertainty.flips) if workspace.windowed else None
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
            shared_windows=shared,
            allele_misread=inputs.painting.allele_misread,
            release_epsilon=eps_release,
            yield_ctx=yield_ctx,
        )
        values.append((model, sample, context))
    return values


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
    return workspace.memo((inputs.component, "component"), lambda: _phase_component(inputs, parameters, workspace))


def _phase_component(inputs, parameters, workspace):
    return _phase_component_with_ties(inputs, parameters, workspace)[0]


def _phase_component_with_ties(inputs, parameters, workspace):
    rates = edge_rates(inputs.painting, inputs.genetic_map, parameters)

    def solve():
        emissions = component_emissions(
            inputs, windowed=workspace.windowed, corrected_rows=workspace.corrected_rows, map_work=workspace.map_work,
        )
        if workspace.apply_read_state is not None:
            workspace.apply_read_state(inputs.component, emissions)
        return _solve_models(inputs, parameters, emissions, rates, workspace.map_work, workspace.concurrent)

    if workspace.memo is None:
        models, parents = solve()
    else:
        models, parents = workspace.memo((inputs.component, "solve"), solve)
    emissions = models[0].E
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
        inputs, models, parents, bin_edges, painting_ties, ties=ties
    )
    site_indices, site_bins, site_alleles, panel_columns = _release_sites(inputs, bin_edges, model.B)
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
        )
        for solved in models
    )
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
    )
    high = high_noncopy(models, releases, parameters.phase_posterior, map_work=map_work)
    # Each painting state's allele on the original painting panel: the painting's order of a phased heterozygote
    # under its label posterior (paint_parity, FP20).
    paint_states = _state_alleles(painting.states, painting.panel_inference, painting.states.n_states)

    def agree_sample(sample):
        agreed = agreement(releases[0][sample], releases[1][sample], site_bins)
        if painting.eligible[sample] and high[sample].any():
            tie_starts = np.searchsorted(site_indices, painting_ties[sample], side="right")
            withhold_local_phase(
                agreed, high[sample], site_bins, tie_starts,
                lambda value: paint_parity(
                    painting, sample, value.calls, value.undetermined, site_bins, panel_columns, paint_states
                ),
            )
        return agreed

    # Samples' agreements and local masks are independent after the origin scan.
    agreed = tuple(map_work(agree_sample, range(model.N)))
    starts = tuple(
        map_work(
            lambda sample: agreed_bin_resets(releases[0][sample], releases[1][sample], agreed[sample], site_bins, model.B),
            range(model.N),
        )
    )
    unanchored = tuple(unanchored_frame_bins(a, site_bins, model.B) for a in agreed)
    chains = edge_chains(
        model,
        mirror,
        [value.chain for value in releases[0]],
        [value.chain for value in releases[1]],
        rates.theta_m,
        starts,
        parameters.phase_posterior,
        unanchored=unanchored,
        map_work=workspace.map_work or map,
    )
    result = PhaseComponentResult(
        cast(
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
        ),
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
    allocate = np.full if allocate is None else allocate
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
        if workspace.memo is None:
            state, ties = _phase_component_with_ties(component, parameters, workspace)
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
                state, ties = _phase_component_with_ties(component, parameters, workspace)
                workspace.memo.save((component.component, "component"), state)
        first, second = state.result.solves
        histories.append(len(first.history) - 1)
        settled.append(first.settled and second.settled)
        objectives.append(first.history)
        candidates.append(len({j[1:] for js in state.junctions for j in js}))
        mirror_row, pairing_row = solve_diagnostics(state, parameters)
        mirrored.append(mirror_row)
        pairing_rows.append(pairing_row)
        indices = lo + state.result.site_indices

        def write_sample(sample, state=state, ties=ties, indices=indices, lo=lo):
            agreed = state.result.agreed[sample]
            tie_bins = ties[sample]
            joins = set(state.withheld.get(sample, ()))
            a, b = state.result.releases[0][sample], state.result.releases[1][sample]
            bridged_ties = set(state.tie_cuts[sample]) - set(a.set_breaks) - set(b.set_breaks)
            calls[sample, indices] = agreed.calls
            undetermined[sample, indices] = np.where(agreed.undetermined, 3, 0)
            breaks[sample].extend(lo + int(state.result.site_indices[i]) - 1 for i in agreed.set_starts)
            return len(tie_bins) - len(bridged_ties), len(joins - tie_bins)

        for sample_ties, sample_joins in (workspace.map_work or map)(write_sample, range(n)):
            tie_breaks += sample_ties
            withheld_joins += sample_joins
        chain_parts.append((index, state.result.chains))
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
