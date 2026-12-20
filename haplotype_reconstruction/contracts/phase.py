"""Declare the component phase seam and the released per-contig phase product.

Owns frozen records, axis/dtype/role metadata and no computation or storage.
Method: docs/methods/family_phase.md (FP01-FP24).
Arrays are owned by the caller/result and borrowed read-only during computation;
frozen records do not freeze NumPy buffers. Labels retain painting row order,
samples retain input order, and bin/site coordinates are never truth-aligned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Protocol

import numpy as np
from numpy.typing import NDArray

from ..core.errors import InvariantError
from .likelihoods import CodedLikelihoods, LikelihoodSlice, LikelihoodView
from .observations import PairArray
from .pedigree import ParentEdges
from .roles import freeze_record_arrays, frozen_array, record_field, schema_field

__all__ = [
    "PhaseObservations",
    "PhaseStates",
    "PhaseBins",
    "PhaseTransitions",
    "PhasePainting",
    "PhaseRefit",
    "PhaseMap",
    "PhaseRates",
    "PhaseInputIdentities",
    "PhaseComponentInputs",
    "PhaseSolve",
    "AlleleUncertainty",
    "SampleRelease",
    "AgreedRelease",
    "MeiosisChain",
    "PhaseComponentResult",
    "PhasedSamples",
    "PhaseDiagnostics",
    "MirroredSolveDiagnostics",
    "PairingDiagnostics",
    "PhaseComponentState",
    "DISPLAYED_UNDETERMINED",
    "ReleaseTables",
    "PhaseSummary",
]


class PhaseCohortSource(Protocol):
    """Borrowed compact redraw laws on the component marker axis."""

    def gather(self, samples, columns) -> np.ndarray: ...


@dataclass(frozen=True)
class PhaseObservations:
    """Component-local evidence, preserving the absolute site and run sample order."""

    __payload_view__: ClassVar[bool] = True

    sample_ids: tuple[str, ...] = record_field("obs")
    positions: np.ndarray = record_field("obs", units="bp")
    absolute_site_indices: np.ndarray = record_field("obs")
    likelihoods: np.ndarray | LikelihoodSlice | CodedLikelihoods | LikelihoodView = record_field("evidence")
    observed: np.ndarray | PairArray = record_field("evidence")
    excluded: np.ndarray = record_field("call")
    loo_frequencies: np.ndarray | PhaseCohortSource = record_field("state", units="probability")
    founder_weights: np.ndarray | None = record_field("state", units="probability", default=None)


@dataclass(frozen=True)
class PhaseStates:
    """Painting labels: trajectory classes followed by BACKGROUND; selected site axis."""

    positions: np.ndarray = record_field("obs", units="bp")
    named_alleles: np.ndarray = record_field("state")
    classes: tuple[tuple[int, ...], ...] = record_field("state")
    background_frequency: np.ndarray = record_field("state")
    n_states: int = record_field("state")


@dataclass(frozen=True)
class PhaseBins:
    """Half-open painting bins, with their selected-site offsets and mean bp centres."""

    starts: np.ndarray = record_field("state")
    stops: np.ndarray = record_field("state")
    centers: np.ndarray = record_field("state", units="bp")
    edges: np.ndarray = record_field("state", units="bp")


@dataclass(frozen=True)
class PhaseTransitions:
    """The recorded painting copying-process factors consumed by phase: per bin edge the probability that a track
    resets, the destination law of a reset (BACKGROUND last), the emissions' site correlation, and the copying
    switch rate (resets per Morgan per track)."""

    reset: np.ndarray = record_field("state", units="probability")
    destination: np.ndarray = record_field("state", units="probability")
    site_correlation: float = record_field("state")
    switch_rate: float = record_field("state", units="Morgan^-1", default=0.0)


@dataclass(frozen=True)
class PhasePainting:
    """Painting fields read by phase; labels and candidate row sets keep their original identities."""

    sample_ids: tuple[str, ...] = record_field("obs", kw_only=True)
    # Original painting panel, on the same site and founder row axes as the refit panel.
    panel_inference: np.ndarray = record_field("state", kw_only=True)
    states: PhaseStates = record_field("state")
    bins: PhaseBins = record_field("state")
    transitions: PhaseTransitions = record_field("state")
    local_keys: np.ndarray = record_field("state")
    eligible: np.ndarray = record_field("call")
    labels: np.ndarray = record_field("call")
    classes: np.ndarray = record_field("call")
    status: np.ndarray = record_field("call")
    member_ids: np.ndarray = record_field("call")
    member_sets: tuple[tuple[int, ...], ...] = record_field("call")
    packed_emissions: np.ndarray | None = record_field("evidence", units="nats")
    robustness_epsilon: float = record_field("state")
    emission_log_floor: float = record_field("state", units="nats")
    window_index: np.ndarray = record_field("state", units="window")
    allele_misread: float = record_field("state", units="probability", default=0.0)
    # The painting's decoded pair path (ComponentPainting.paths; -1 for ineligible samples): the tie scan reads it
    # inside guarded abstention gaps (FP11). None (hand-built inputs): the released tracks alone.
    paths: np.ndarray | None = record_field("call", default=None, kw_only=True)
    # The painting's label posterior (ComponentPainting.pair_states / pair_masses, 4.36): the PAIR_MASS_TOP largest
    # faithful unordered state pairs and their masses per sample and bin. Local-phase withholding and the site-error
    # fit read them instead of a release level; None (hand-built inputs): the released tracks.
    pair_states: np.ndarray | None = record_field("state", default=None, kw_only=True)
    pair_masses: np.ndarray | None = record_field("state", units="probability", default=None, kw_only=True)

    def __post_init__(self) -> None:
        raw = np.asarray(self.window_index)
        if raw.size and (raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer)):
            raise InvariantError(f"PhasePainting.window_index must have integer dtype; got {raw.dtype}")
        win = np.asarray(raw, dtype=np.int64)
        n_bins = len(self.bins.starts)
        if win.ndim != 1 or len(win) != n_bins:
            raise InvariantError(f"PhasePainting.window_index must have shape ({n_bins},); got {win.shape}")
        if n_bins > 0:
            if int(win[0]) != 0:
                raise InvariantError(f"PhasePainting.window_index must start at 0; got {int(win[0])}")
            if n_bins > 1:
                diffs = np.diff(win)
                if np.any((diffs < 0) | (diffs > 1)):
                    raise InvariantError("PhasePainting.window_index must be non-decreasing contiguous 0..W-1")
        object.__setattr__(self, "window_index", frozen_array(win, np.int64))


@dataclass(frozen=True)
class PhaseRefit:
    """Refit scaffold and exact chromosome-wide prior counts (all components, called cells only)."""

    positions: np.ndarray = record_field("obs", units="bp")
    inference: np.ndarray = record_field("state")
    prior_ones: int = record_field("state")
    prior_called: int = record_field("state")


@dataclass(frozen=True)
class PhaseRates:
    """Named per-bin-edge probabilities; storage never precedes their decisions. reset: a label track resets (the
    painting's copying process, its destination law in ``destination`` [S]; None = uniform)."""

    reset: np.ndarray = record_field("state", units="probability")
    theta_m: np.ndarray = record_field("state", units="probability")
    alpha: np.ndarray = record_field("state", units="probability")
    beta: np.ndarray = record_field("state", units="probability")
    destination: np.ndarray | None = record_field("state", units="probability", default=None)


@dataclass(frozen=True)
class PhaseMap:
    """Explicit genetic distances between successive bin centres, protected bp intervals, and optional exact
    per-observation cumulative genetic coordinates (Morgans) on ``PhaseObservations.positions``."""

    distance_morgans: np.ndarray = record_field("state", units="Morgans")
    protected: tuple[tuple[int, int], ...] = record_field("state", units="bp")
    site_cum_morgans: np.ndarray | None = record_field("state", units="Morgans", default=None, kw_only=True)
    bin_cum_morgans: np.ndarray | None = record_field("state", units="Morgans", default=None, kw_only=True)


@dataclass(frozen=True)
class PhaseInputIdentities:
    """Upstream derivation identities supplied by the canonical stage reader.

    The pedigree content identity and shared map semantic identity are verified
    at the adapter boundary; the store validates the other three record identities.
    Neutral component fixtures have no store identities and use None.
    """

    evidence: str = record_field("state")
    painting: str = record_field("state")
    refit: str = record_field("state")
    pedigree: str = record_field("state")
    genetic_map: str = record_field("state")


@dataclass(frozen=True)
class PhaseComponentInputs:
    """Complete scientific inputs of one component; no task, storage route or worker count."""

    identities: PhaseInputIdentities | None = record_field("state", default=None, kw_only=True)
    contig: str = record_field("obs")
    component: int = record_field("state")
    observations: PhaseObservations = record_field("evidence")
    painting: PhasePainting = record_field("state")
    refit: PhaseRefit = record_field("state")
    pedigree: ParentEdges = record_field("call")
    genetic_map: PhaseMap = record_field("state")


@dataclass(frozen=True)
class PhaseSolve:
    """Final labels and copy sources of one convention solve; all are inference state."""

    X: NDArray[np.int64] = record_field("state", storage_dtype=np.int8)
    V: NDArray[np.int8] = record_field("state")
    history: tuple[float, ...] = record_field("state", units="nats")
    settled: bool = record_field("state")
    pairings: tuple[tuple[int, int, float], ...] = record_field("state")
    pairing_moves: tuple[tuple[int, int, float], ...] = record_field("state")


@dataclass(frozen=True)
class AlleleUncertainty:
    """CAL2 evidence and selected-allele disagreement in fixed sample/homologue order."""

    evidence: np.ndarray = record_field("state", units="nats")
    flips: np.ndarray = record_field("state")
    logit_prior: float = record_field("state", units="nats")


@dataclass(frozen=True)
class SampleRelease:
    """One solve's sample release; chain probabilities remain float64 until the release test."""

    calls: np.ndarray = record_field("call")
    undetermined: np.ndarray = record_field("call")
    set_breaks: tuple[int, ...] = record_field("call")
    scores: np.ndarray | None = record_field("report")
    chain: np.ndarray | None = record_field("state")


@dataclass(frozen=True)
class AgreedRelease:
    """Both solves' agreement in default orientation, with new-set site indices."""

    calls: np.ndarray = record_field("call")
    undetermined: np.ndarray = record_field("call")
    set_starts: np.ndarray = record_field("call")
    scores: np.ndarray | None = record_field("report")


@dataclass(frozen=True)
class MeiosisChain:
    """Released parental source per bin; float32 support is storage after the float64 decision."""

    source: np.ndarray = record_field("state")
    support: np.ndarray = record_field("state")
    reset: np.ndarray = record_field("state")


@dataclass(frozen=True)
class PhaseComponentResult:
    """Component release and the two final solves, ready for a contig adapter."""

    solves: tuple[PhaseSolve, PhaseSolve] = record_field("state")
    site_indices: np.ndarray = record_field("state")
    site_bins: np.ndarray = record_field("state")
    site_alleles: np.ndarray = record_field("state")
    uncertainty: tuple[AlleleUncertainty, AlleleUncertainty] = record_field("state")
    releases: tuple[tuple[SampleRelease, ...], tuple[SampleRelease, ...]] = record_field("call")
    agreed: tuple[AgreedRelease, ...] = record_field("call")
    chains: tuple[MeiosisChain, ...] = record_field("state")


@dataclass(frozen=True)
class MirroredSolveDiagnostics:
    """Both convergence states and junction counts, retaining mirror objective history."""

    sweeps: int = record_field("report", units="count")
    settled: bool = record_field("state")
    objective: tuple[float, ...] = record_field("report", units="nats")
    junction_candidates: int = record_field("report", units="count")
    default_settled: bool = record_field("state")
    default_junction_candidates: int = record_field("report", units="count")


@dataclass(frozen=True)
class PairingDiagnostics:
    """Joint pairing candidates, accepted moves and the ambiguity breaks they add."""

    candidates: int = record_field("report", units="count")
    moves: int = record_field("report", units="count")
    mirrored_moves: int = record_field("report", units="count")
    ambiguous: int = record_field("report", units="count")
    breaks: int = record_field("report", units="count")


@dataclass(frozen=True)
class PhaseDiagnostics:
    """Scientific release counts and both solve histories; execution timing stays outside.

    Component entries remain in upstream component order. A skipped component
    has a zero history-step count, settled=True and objective=(); its optional
    mirror/pairing entry is None.
    """

    history_steps: tuple[int, ...] = record_field("report", units="count")
    settled: tuple[bool, ...] = record_field("state")
    objective: tuple[tuple[float, ...], ...] = record_field("report", units="nats")
    junction_candidates: tuple[int, ...] = record_field("report", units="count")
    withheld_joins: int = record_field("report", units="count")
    tie_breaks: int = record_field("report", units="count")
    called_alleles: int = record_field("report", units="count")
    phased_heterozygotes: int = record_field("report", units="count")
    unphased_heterozygotes: int = record_field("report", units="count")
    phase_sets: int = record_field("report", units="count")
    mirrored_solves: tuple[MirroredSolveDiagnostics | None, ...] = record_field("report")
    pairings: tuple[PairingDiagnostics | None, ...] = record_field("report")

    @property
    def sweeps(self) -> tuple[int, ...]:
        """Report value len(history)-1, including repeated sweep initial objectives."""
        return self.history_steps

    @property
    def converged(self) -> bool:
        """Every component settled before the sweep cap in both ascents."""
        return all(self.settled)


@dataclass(frozen=True)
class PhasedSamples:
    """Per-contig released phase and phase-set boundaries."""

    contig: str = record_field("obs")
    sample_ids: tuple[str, ...] = record_field("obs")
    positions: np.ndarray = record_field("obs", units="bp")
    component_ids: np.ndarray = record_field("state")
    bin_edges: np.ndarray = record_field("state", units="bp")
    bin_edge_offsets: np.ndarray = record_field("state")
    bin_centers: np.ndarray = record_field("state", units="bp")
    calls: np.ndarray = record_field("call")
    coverage: np.ndarray = record_field("call")
    coverage_offsets: np.ndarray = record_field("call")
    edges_identity: str = record_field("state")
    frame_undetermined: np.ndarray = record_field("call")
    phase_breaks: np.ndarray = record_field("call")
    phase_break_offsets: np.ndarray = record_field("call")
    chain_source: np.ndarray = record_field("state")
    chain_support: np.ndarray = record_field("state")
    chain_reset: np.ndarray = record_field("state")
    diagnostics: PhaseDiagnostics = record_field("report", kw_only=True)
    schema: int = schema_field(1)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def component_bin_edges(self, component: int) -> np.ndarray:
        """Borrow the component's unchanged half-open painting/fallback bin edges."""
        n_components = len(self.bin_edge_offsets) - 1
        if component < 0 or component >= n_components:
            raise IndexError(f"component {component} out of range for {n_components} components")
        return self.bin_edges[self.bin_edge_offsets[component] : self.bin_edge_offsets[component + 1]]


@dataclass(frozen=True)
class PhaseComponentState:
    """Decision-bearing component intermediates for oracle replay and adjacent-unit composition.

    These are inference state, not execution diagnostics. The seam exposes them
    because final calls alone cannot prove that the same solve path was followed.
    """

    emissions: np.ndarray = record_field("evidence", units="nats")
    rates: PhaseRates = record_field("state")
    parents: np.ndarray = record_field("call")
    junctions: tuple[tuple[tuple[int, int, int, int], ...], ...] = record_field("state")
    withheld: dict[int, tuple[int, ...]] = record_field("call")
    pairing: dict[int, tuple[int, ...]] = record_field("call")
    break_bins: tuple[tuple[int, ...], ...] = record_field("call")
    tie_cuts: tuple[tuple[int, ...], ...] = record_field("call")
    starts: tuple[tuple[np.ndarray, np.ndarray], ...] = record_field("state")
    result: PhaseComponentResult = record_field("call")


# Bit 1 marks displayed phase ambiguity in int8 frame flags.
DISPLAYED_UNDETERMINED = 2


@dataclass(frozen=True)
class ReleaseTables:
    """Owned factors for one sample's exact block posterior; label axes preserve native scan order."""

    emissions: np.ndarray = record_field("state", units="nats")
    transition0: np.ndarray = record_field("state", units="nats")
    transition1: np.ndarray = record_field("state", units="nats")
    gauge_transition: np.ndarray = record_field("state", units="nats")
    labels0: np.ndarray = record_field("state")
    labels1: np.ndarray = record_field("state")
    kinds: np.ndarray = record_field("state")


@dataclass(frozen=True)
class PhaseSummary:
    """Native per-contig summary columns; elapsed time is supplied from execution records."""

    contig: str = record_field("obs")
    samples: int = record_field("report", units="count")
    sites: int = record_field("report", units="count")
    components: int = record_field("report", units="count")
    sweeps: int = record_field("report", units="count")
    settled: bool = record_field("report")
    objective: float = record_field("report", units="nats")
    junction_candidates: int = record_field("report", units="count")
    withheld_joins: int = record_field("report", units="count")
    tie_breaks: int = record_field("report", units="count")
    called_alleles: int = record_field("report", units="count")
    phased_heterozygotes: int = record_field("report", units="count")
    unphased_heterozygotes: int = record_field("report", units="count")
    phase_sets: int = record_field("report", units="count")
    elapsed_seconds: float | None = record_field("diagnostic", units="seconds", default=None)
