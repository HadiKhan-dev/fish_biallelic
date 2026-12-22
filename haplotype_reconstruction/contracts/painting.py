"""Painting records, supplied release views and explicit selective payload layout.

Owns immutable state/bin/transition records, released calls, the decoded pair path and a top-k summary of the
release chain's pair posterior (4.34), not full posterior buffers. Panel row paths and optional packed emissions
travel as independent top-level payload items; adapters supply assembly for panel views.
Pure release views perform no I/O.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numba import prange
from numpy.typing import NDArray

from ..core.errors import InputError, InvariantError
from ..core.kernels import kernel
from ..core.ties import TieCounts
from .likelihoods import readonly
from .panels import ComponentPanel, FounderComponent, PreparedPanel, materialise_released
from .payload import from_payload, to_payload
from .roles import freeze_record_arrays, record_field, require_schema, schema_field

if TYPE_CHECKING:
    from ..science.painting.parameters import PaintingParameters


class TrackStatus(IntEnum):
    """Scientific meaning of one released track in one bin (stored as uint8)."""

    INELIGIBLE_NO_EVIDENCE = 0
    LOW_POSTERIOR_ABSTENTION = 1
    SINGLETON_NAMED = 2
    POOLED_EQUIVALENCE = 3
    BACKGROUND = 4
    UNANCHORED_TRAJECTORY = 5
    LOCAL_ALLELE_EQUIVALENCE = 6
    SWITCH_INTERVAL = 7


@dataclass(frozen=True)
class PaintedChunk:
    __payload_view__: ClassVar[bool] = True
    "Derived release of both tracks on [start, end) bp; never stored."
    start: int = record_field("call", units="bp", stored=False)
    end: int = record_field("call", units="bp", stored=False)
    labels: tuple[int, int] = record_field("call", stored=False)
    members: tuple[tuple[int, ...], tuple[int, ...]] = record_field("call", stored=False)


def coalesce_chunks(
    edges: np.ndarray,
    labels: np.ndarray,
    classes: np.ndarray,
    status: np.ndarray,
    members: np.ndarray,
    member_sets: tuple[tuple[int, ...], ...],
) -> list[PaintedChunk]:
    """Coalesce adjacent bins with equal labels, classes, status and members on both tracks."""
    if labels.shape[1] == 0:
        return []
    n_bins = labels.shape[1]
    changed = np.zeros(n_bins, dtype=np.bool_)
    changed[0] = True
    for grid in (labels, classes, status, members):
        changed[1:] |= (grid[0, 1:] != grid[0, :-1]) | (grid[1, 1:] != grid[1, :-1])
    starts = np.flatnonzero(changed)
    stops = np.r_[starts[1:], n_bins]
    return [
        PaintedChunk(
            int(edges[start]),
            int(edges[stop]),
            (int(labels[0, start]), int(labels[1, start])),
            (member_sets[members[0, start]], member_sets[members[1, start]]),
        )
        for start, stop in zip(starts, stops, strict=True)
    ]


def call_frequency(named_alleles: NDArray[np.int8]) -> NDArray[np.float64]:
    """float64[L_s]: (1 + ALT calls) / (2 + calls) over the classes at each site, the Beta(1, 1) posterior mean of the
    called class alleles: the ALT probability given to a class's UNCALLED allele."""
    alt_calls = np.sum(named_alleles == 1, axis=0)
    calls = np.sum(named_alleles >= 0, axis=0)
    return (1.0 + alt_calls) / (2.0 + calls)


def state_alt_probabilities(
    named_alleles: NDArray[np.int8], uncalled_frequency: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Called class alleles, otherwise the frequency of the panel's calls at the site (call_frequency; PR01).

    Shared by PaintingStates and the emissions producer; no clipping or prior. An uncalled founder allele is not an
    unexplained copy: it keeps the panel's own frequency whatever BACKGROUND's law is.
    """
    fill = call_frequency(named_alleles) if uncalled_frequency is None else uncalled_frequency
    return np.where(named_alleles >= 0, named_alleles, fill[None, :]).astype(np.float64)


@dataclass(frozen=True)
class PaintingStates:
    """State alphabet of one component: C trajectory classes plus BACKGROUND (state C).

    site_indices: int64[L_s] selected sites as indices into the component
        panel's positions (kept sites with at least one inference call).
    positions: int64[L_s] their bp positions (strictly increasing).
    named_alleles: int8[C, L_s] each class's allele at the selected sites,
        -1 where the class is uncalled. No two classes are equal.
    classes: tuple of C tuples of component-local founder rows (ascending);
        classes are ordered by their first row.
    background_frequency: float64[L_s] BACKGROUND's ALT probability: the law of a copy that is no class of the
        panel, the sites' cohort ALT allele frequency (science.shared.misfit) when the panel carries it
        (ComponentPanel.cohort_alt), else the frequency of the panel's own calls (call_frequency).
    """

    site_indices: NDArray[np.int64] = record_field("state", units="site")
    positions: NDArray[np.int64] = record_field("obs", units="bp")
    named_alleles: NDArray[np.int8] = record_field("state")
    classes: tuple[tuple[int, ...], ...] = record_field("state")
    background_frequency: NDArray[np.float64] = record_field("state", units="probability")

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def n_states(self) -> int:
        """S = C + 1 (BACKGROUND is the last state)."""
        return len(self.classes) + 1

    @property
    def n_sites(self) -> int:
        return len(self.positions)

    @property
    def anchored(self) -> np.ndarray:
        """bool[C]: the class is called at some selected site (else UNANCHORED)."""
        return np.any(self.named_alleles >= 0, axis=1)

    def alt_probability(self) -> np.ndarray:
        """float64[C, L_s]: each class's ALT probability (its call, else the frequency of the panel's calls)."""
        return state_alt_probabilities(self.named_alleles)

    def public_state_ids(self) -> np.ndarray:
        """int32[S]: anchored classes keep their index; unanchored classes and
        BACKGROUND map to the public UNKNOWN index C."""
        result = np.arange(self.n_states, dtype=np.int32)
        result[:-1][~self.anchored] = self.n_classes
        return result

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class PaintingBins:
    """Consecutive runs of selected sites (B bins, B >= 1 when L_s >= 1), nested inside W reference windows.

    starts, stops: int64[B] half-open ranges into the selected sites; every bin lies strictly within one reference
        window and satisfies the Morgan span and site-cap bounds (empty intervals omitted).
    centers: float64[B] mean bp position of each bin's sites (transition distances).
    edges: int64[B + 1] bp boundaries: bin b owns [edges[b], edges[b + 1]);
        edges[0] = first site, edges[B] = last site + 1, and an inner edge is
        floor((last site of b - 1 + first site of b + 1) / 2).
    window_index: int64[B] non-decreasing contiguous 0..W-1 parent reference window index of every fine bin
        (empty int64[0] when B == 0; 0..W-1 when built directly on the reference-window grid).
    """

    starts: NDArray[np.int64] = record_field("state", units="site")
    stops: NDArray[np.int64] = record_field("state", units="site")
    centers: NDArray[np.float64] = record_field("state", units="bp")
    edges: NDArray[np.int64] = record_field("state", units="bp")
    window_index: NDArray[np.int64] = record_field("state", units="window")

    @property
    def n_bins(self) -> int:
        return len(self.starts)

    @property
    def n_windows(self) -> int:
        return int(self.window_index[-1]) + 1 if len(self.window_index) else 0

    def __post_init__(self) -> None:
        raw = np.asarray(self.window_index)
        if raw.size and (raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer)):
            raise InvariantError(f"PaintingBins.window_index must have integer dtype; got {raw.dtype}")
        win = np.asarray(raw, dtype=np.int64)
        n_bins = len(self.starts)
        if win.ndim != 1 or len(win) != n_bins:
            raise InvariantError(f"PaintingBins.window_index must have shape ({n_bins},); got {win.shape}")
        if n_bins > 0:
            if int(win[0]) != 0:
                raise InvariantError(f"PaintingBins.window_index must start at 0; got {int(win[0])}")
            if n_bins > 1:
                diffs = np.diff(win)
                if np.any((diffs < 0) | (diffs > 1)):
                    raise InvariantError("PaintingBins.window_index must be non-decreasing contiguous 0..W-1")
        if (
            not isinstance(self.window_index, np.ndarray)
            or self.window_index.dtype != np.int64
            or not self.window_index.flags.c_contiguous
        ):
            object.__setattr__(self, "window_index", np.ascontiguousarray(win, dtype=np.int64))
        freeze_record_arrays(self)


@dataclass(frozen=True)
class PaintingTransitions:
    """The label-level copying transition of one component, with its copying-process parameters
    (science.painting.transitions).

    n_states: S (classes + BACKGROUND, BACKGROUND last).
    reset: float64[B - 1], per bin edge e (between bins e and e + 1), rho_e, the probability that a track resets; a
        track that resets copies a label drawn from ``destination``. Per track P(i -> i) = 1 - rho (1 - pi_i) and
        P(i -> j) = rho pi_j; the two tracks of a sample move independently.
    destination: float64[S], pi: BACKGROUND the unexplained copy's mass, each class an equal share of the rest.
    switch_rate: r, resets per Morgan per track.
    error_share, error_rate: the panel-error chain's stationary error share and total rate per bp (a run starts at
        share x rate and ends at (1 - share) x rate per bp; painting.fidelity; 0 when it has no error state).
    site_correlation: r of the design effect 1 + (n - 1) r that divided each sample's bin log emission,
        with n informative sites in its reference window (PaintingTransitions.site_correlation;
        0 = untempered); consumers of the emissions (pedigree's source
        chain) apply the same.
    """

    n_states: int = record_field("state")
    reset: NDArray[np.float64] = record_field("state", units="probability")
    destination: NDArray[np.float64] = record_field("state", units="probability")
    switch_rate: float = record_field("state", units="Morgan^-1", default=0.0)
    error_share: float = record_field("state", units="probability", default=0.0)
    error_rate: float = record_field("state", units="per bp", default=0.0)
    site_correlation: float = record_field("state", default=0.0)

    def track(self) -> NDArray[np.float64]:
        """float64[B - 1, 2, S]: per edge, the probability of staying on each label and of moving into it
        (science.painting.transitions.track_transition)."""
        reset = np.asarray(self.reset, dtype=np.float64)[:, None]
        destination = np.asarray(self.destination, dtype=np.float64)[None, :]
        out = np.empty((reset.shape[0], 2, destination.shape[1]))
        out[:, 0, :] = 1.0 - reset * (1.0 - destination)
        out[:, 1, :] = reset * destination
        return np.ascontiguousarray(out)

    def switch_unit(self) -> float:
        """The median over edges of the log-probability cost of one track change between two classes against staying
        on a class (nats)."""
        if len(self.reset) == 0 or self.n_states < 2:
            return 0.0
        rho = np.asarray(self.reset, dtype=np.float64)
        share = float(self.destination[0])
        with np.errstate(divide="ignore"):
            costs = np.where(rho * share > 0.0, np.log1p(-rho * (1.0 - share)) - np.log(rho * share), np.inf)
        return float(np.median(costs))

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class ComponentPainting:
    """The released painting of one component (N samples, B bins, S states).

    panel: the founder panel painted (assembly's component after label
        continuity); rows of every grid below are its component-local rows.
        None when the product was loaded without panels (records.load(..., assembly=None)).
    states, bins, transitions: the HMM's state alphabet, bins and transition
        table. Pedigree uses evidence releases on the refitted reference grid.
    local_keys: int32[B, S] per-bin allele-equivalence keys of the states.
    eligible: bool[N] the sample has an observed informative GL row at a
        selected site of the component (else it abstains everywhere).
    labels: int32[N, 2, B] released founder row of a SINGLETON_NAMED track, else -1.
    classes: int32[N, 2, B] released class (stage 1) or local key
        (LOCAL_ALLELE_EQUIVALENCE), -1 when abstaining or SWITCH_INTERVAL.
    status: uint8[N, 2, B] :class:`TrackStatus`.
    direct: bool[N, 2, B] the released class is called and read-observed at an
        informative selected site of the bin (direct callability).
    member_ids: int32[N, 2, B] indices into ``member_sets`` (0 = empty set).
    member_sets: interned ascending tuples of candidate founder rows; [0] = ().
    switch_counts: int64[N] minimum unordered track changes of the Viterbi
        path (a pure track swap is gauge, not a switch); 0 if ineligible.
    packed_emissions: float64[N, S (S + 1) / 2, B] upper-triangle binned log
        emissions when available for scalar callers. The projected fine calculation keeps its
        scores local to the component and leaves this field empty.
    paths: int8[N, 2, B] the decoded pair path: each track's Viterbi state (class index, BACKGROUND = C) per bin in
        the run's tie convention and the canonical track order (the states every released stage-1 track names);
        -1 for ineligible samples. Family phase reads it inside abstention gaps (guarded tie boundaries, FP11).
    pair_states: uint8[N, B, P, 2] and pair_masses: float32[N, B, P], P = PAIR_MASS_TOP: the release chain's P
        largest posterior masses of unordered state pairs (first <= second) with both tracks copying faithfully (the
        masses qF sums), in decreasing mass; 1 - their sum is the remainder (other pairs and every panel-error
        state). The contamination screen reads them as the painted genotype's law, the founder refit as held-out
        carrier weights (FR08), and the family phase
        in its site errors and local-phase withholding (4.36).
    published_status: uint8[N, 2, B] and published_member_ids: int32[N, 2, B] (indices into ``member_sets``): the
        published calls, the same release rule at the shared release posterior RELEASE_POSTERIOR (4.36). The
        release above (labels .. member_ids) is at the evidence level minimum_release_posterior and is read by the
        pedigree's reference decode and the family phase's tie boundaries; user-facing outputs and the
        founder release read :meth:`published_view`. None in products made without them (every published track is
        then the release).
    """

    panel: ComponentPanel | None = record_field("state", stored=False, default=None, kw_only=True)
    states: PaintingStates = record_field("state")
    bins: PaintingBins = record_field("state")
    transitions: PaintingTransitions = record_field("state")
    local_keys: NDArray[np.int32] = record_field("state")
    eligible: NDArray[np.bool_] = record_field("state")
    labels: NDArray[np.int32] = record_field("call", storage_dtype=np.int8)
    classes: NDArray[np.int32] = record_field("call", storage_dtype=np.int8)
    status: NDArray[np.uint8] = record_field("call")
    direct: NDArray[np.bool_] = record_field("call")
    member_ids: NDArray[np.int32] = record_field("call")
    member_sets: tuple[tuple[int, ...], ...] = record_field("call")
    switch_counts: NDArray[np.int64] = record_field("call")
    published_status: NDArray[np.uint8] | None = record_field("call", default=None, kw_only=True)
    published_member_ids: NDArray[np.int32] | None = record_field("call", default=None, kw_only=True)
    packed_emissions: NDArray[np.float64] | None = record_field(
        "state",
        units="nats",
        stored=False,
        default=None,
        kw_only=True,
    )
    label_error: NDArray[np.float32] | None = record_field("report", units="probability", default=None, kw_only=True)
    """Optional opt-in diagnostic (4.21 ADVICE2 11.1): (u, v_0, v_1) per sample and bin, u the posterior probability
    that the released pair of local classes is wrong and v_t that track t's released label is wrong (dosage-aware for
    two copies of one class), from the untempered chain (science.painting.parameters.LABEL_ERROR_CORRELATION = 0)
    summed over all fidelity states; NaN where nothing is released. A working score, not a calibrated probability.
    Family phase uses
    ``pair_masses``. Pedigree uses only the reference-grid evidence releases. This optional statistic is
    computed only for diagnostic callers."""
    genotype_laws: NDArray[np.float32] | None = record_field(
        "state",
        units="probability",
        default=None,
        kw_only=True,
        stored=False,
    )
    """Reference and ALT homozygote probabilities from the release chain's label-pair posterior."""
    paths: NDArray[np.int8] | None = record_field("call", default=None, kw_only=True)
    pair_states: NDArray[np.uint8] | None = record_field("state", default=None, kw_only=True)
    pair_masses: NDArray[np.float32] | None = record_field("state", units="probability", default=None, kw_only=True)
    held_out_cells: NDArray[np.int32] | None = record_field("call", default=None, kw_only=True)
    """Optional leave-one-site-out carrier override cells (sample, selected-site index), kept None in current
    paintings and retained as optional fields for checkpoint compatibility with stored schema-6 records."""
    held_out_rows: NDArray[np.int16] | None = record_field("call", default=None, kw_only=True)
    held_out_routes: NDArray[np.int64] | None = record_field("report", units="cells", default=None, kw_only=True)
    """Optional route counts matching ``held_out_cells`` when present, else None."""

    def published_view(self) -> ComponentPainting:
        """This component with its published calls (published_status) in place of the evidence release: the same
        record, whose labels, classes, status, direct flags and member ids are those of the release rule at
        RELEASE_POSTERIOR. A published stage-1 track keeps its evidence label and class (the same decoded state); a
        LOCAL_ALLELE_EQUIVALENCE track names its bin's local key of the decoded state; abstaining and interval
        tracks name no class. Itself when the product has no published calls."""
        if self.published_status is None:
            return self
        if self.published_member_ids is None:
            raise InvariantError("published painting view requires published_member_ids when published_status is set")
        status = np.asarray(self.published_status)
        member_ids = np.asarray(self.published_member_ids)
        expected_shape = np.asarray(self.classes).shape
        if status.shape != expected_shape:
            raise InvariantError(
                f"published_status shape {status.shape} does not match painting shape {expected_shape}"
            )
        if member_ids.shape != expected_shape:
            raise InvariantError(
                f"published_member_ids shape {member_ids.shape} does not match painting shape {expected_shape}"
            )
        local = status == int(TrackStatus.LOCAL_ALLELE_EQUIVALENCE)
        stage_one = np.isin(status, _STAGE_ONE_STATUSES)
        classes = np.where(stage_one, self.classes, -1).astype(np.int32)
        if np.any(local):
            if self.paths is None:
                raise InvariantError(
                    "published painting view requires decoded paths for LOCAL_ALLELE_EQUIVALENCE tracks"
                )
            paths = np.asarray(self.paths)
            if paths.shape != expected_shape:
                raise InvariantError(
                    f"decoded paths shape {paths.shape} does not match painting shape {expected_shape}"
                )
            local_keys = np.asarray(self.local_keys)
            if local_keys.ndim != 2 or local_keys.shape[0] != expected_shape[2]:
                raise InvariantError(
                    f"local_keys shape {local_keys.shape} does not match painting bin count {expected_shape[2]}"
                )
            sample, track, bin_index = np.nonzero(local)
            states = paths[sample, track, bin_index].astype(np.int64, copy=False)
            if np.any((states < 0) | (states >= local_keys.shape[1])):
                raise InvariantError("published painting view found out-of-range decoded state index")
            classes[sample, track, bin_index] = local_keys[bin_index, states]
        labels = np.where(status == int(TrackStatus.SINGLETON_NAMED), self.labels, -1).astype(np.int32)
        return replace(
            self, labels=labels, classes=classes, status=status, direct=np.asarray(self.direct) & (classes >= 0),
            member_ids=member_ids, published_status=None, published_member_ids=None,
        )

    def held_out_labels(self, *, copy: bool = True) -> np.ndarray:
        """int16[N, 2, L_s]: the site allele-loss estimator's carriers at the selected sites (states.positions): the
        released labels of each site's bin with the held-out cells replaced (held_out_cells).

        Reuses the fresh writable ``int16`` array allocated by ``site_labels`` instead of copying it a second time.
        When no cells are held out and ``copy=False``, allows ``site_labels`` to return a read-only view when
        ``self.labels`` already maps 1:1 to ``states.positions`` as ``int16``.
        """
        if self.held_out_cells is None or self.held_out_rows is None:
            raise InvariantError("this painting carries no held-out carriers")
        cells = np.asarray(self.held_out_cells, dtype=np.int64).reshape(-1, 2)
        rows = np.asarray(self.held_out_rows, dtype=np.int16).reshape(-1, 2)
        positions = np.asarray(self.states.positions, dtype=np.int64)
        no_held_out = len(cells) == 0 and len(rows) == 0
        base = self.site_labels(positions, copy=False) if (no_held_out and not copy) else self.site_labels(positions)
        labels = np.asarray(base, dtype=np.int16)
        if no_held_out:
            return labels
        if not labels.flags.writeable or (copy and np.shares_memory(labels, self.labels)):
            labels = np.array(labels, dtype=np.int16, copy=True)
        labels[cells[:, 0], 0, cells[:, 1]] = rows[:, 0]
        labels[cells[:, 0], 1, cells[:, 1]] = rows[:, 1]
        return labels

    @property
    def interval(self) -> tuple[int, int]:
        """First and last bp position of the component panel (needs the panel)."""
        if self.panel is None:
            raise InvariantError("painting panel was not reconstructed")
        positions = self.panel.positions
        return (int(positions[0]), int(positions[-1]))

    def chunks(self, sample: int) -> list[PaintedChunk]:
        """Released chunks of one sample: consecutive bins with equal (label, class,
        status, members) on both tracks coalesce; ineligible samples have none."""
        if not self.eligible[sample] or self.bins.n_bins == 0:
            return []
        return coalesce_chunks(
            self.bins.edges,
            self.labels[sample],
            self.classes[sample],
            self.status[sample],
            self.member_ids[sample],
            self.member_sets,
        )

    def carrier_observed(
        self, positions: np.ndarray, columns: np.ndarray, observed: np.ndarray, n_rows: int
    ) -> np.ndarray:
        """bool[K, L]: founder row k at bp ``positions[j]`` is observed by a painted carrier: some
        eligible sample whose released track at that site names k in its member set (named, pooled, local
        equivalence or switch interval) has read depth there (``observed`` bool [N, L_e] at evidence columns
        ``columns`` int64 [L]). False outside the painting bins."""
        positions = np.asarray(positions, dtype=np.int64)
        if self.bins.n_bins == 0:
            return np.zeros((n_rows, len(positions)), dtype=np.bool_)
        bins = np.searchsorted(self.bins.edges, positions, side="right") - 1
        bins[(bins < 0) | (bins >= self.bins.n_bins)] = -1
        offsets = np.zeros(len(self.member_sets) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(rows) for rows in self.member_sets])
        rows = np.asarray([row for members in self.member_sets for row in members], dtype=np.int64)
        col_arr = np.asarray(columns, dtype=np.int64)
        if not (col_arr.flags.c_contiguous and col_arr.flags.writeable):
            col_arr = np.array(col_arr, dtype=np.int64, order="C", copy=True)
        return _carrier_observed_kernel(
            readonly(self.member_ids, np.int32),
            offsets,
            rows,
            readonly(self.eligible, np.bool_),
            bins.astype(np.int64),
            col_arr,
            np.ascontiguousarray(observed, dtype=np.bool_),
            int(n_rows),
        )

    def site_labels(self, positions: np.ndarray, *, copy: bool = True) -> np.ndarray:
        """int16[N, 2, L] released labels at bp ``positions`` (sorted); -1 outside the bins.

        With ``copy=False``, returns a read-only view of ``self.labels`` without copying when ``self.labels`` is
        already ``int16`` and ``positions`` maps 1:1 to bins ``0..n_bins - 1``. Otherwise fills the output in
        bounded ``<= 32 MiB`` gather chunks to avoid a full-size temporary fancy-index copy.
        """
        positions = np.asarray(positions, dtype=np.int64)
        n_samples = len(self.eligible)
        n_sites = len(positions)
        if self.bins.n_bins == 0:
            return np.full((n_samples, 2, n_sites), -1, dtype=np.int16)
        bins = np.searchsorted(self.bins.edges, positions, side="right") - 1
        inside = (bins >= 0) & (bins < self.bins.n_bins)
        all_inside = bool(np.all(inside))
        is_identity_map = (
            all_inside
            and n_sites == self.bins.n_bins
            and (n_sites == 0 or (bins[0] == 0 and bool(np.all(bins[1:] == bins[:-1] + 1))))
        )
        if is_identity_map:
            if not copy and self.labels.dtype == np.int16:
                view = self.labels.view()
                view.flags.writeable = False
                return view
            return np.array(self.labels, dtype=np.int16, copy=True)
        if n_samples == 0 or n_sites == 0 or not bool(np.any(inside)):
            return np.full((n_samples, 2, n_sites), -1, dtype=np.int16)
        # Single-pass zero-temporary compiled projection when labels are C-contiguous int8/int16/int32 (F245).
        if (
            isinstance(self.labels, np.ndarray)
            and self.labels.ndim == 3
            and self.labels.shape[0] == n_samples
            and self.labels.shape[1] == 2
            and self.labels.flags.c_contiguous
            and self.labels.dtype in (np.int8, np.int16, np.int32)
        ):
            mapped_bins = np.where(inside, bins, -1).astype(np.int64, copy=False)
            result = np.empty((n_samples, 2, n_sites), dtype=np.int16)
            _gather_site_labels(readonly(self.labels, self.labels.dtype), readonly(mapped_bins, np.int64), result)
            return result
        result = np.full((n_samples, 2, n_sites), -1, dtype=np.int16)
        if all_inside:
            src_bins = bins
            dst_cols = None
            contiguous_dst = True
            dst_start = 0
        else:
            dst_cols = np.flatnonzero(inside)
            src_bins = bins[dst_cols]
            contiguous_dst = int(dst_cols[-1]) - int(dst_cols[0]) + 1 == len(dst_cols)
            dst_start = int(dst_cols[0])
        n_in = len(src_bins)
        cell_bytes = 2 * max(2, int(self.labels.dtype.itemsize))
        chunk_budget = max(1, int(_SITE_LABEL_CHUNK_BYTES))
        row_step = max(1, chunk_budget // max(1, n_in * cell_bytes))
        col_step = max(1, chunk_budget // max(1, row_step * cell_bytes))
        for s0 in range(0, n_samples, row_step):
            s1 = min(n_samples, s0 + row_step)
            for c0 in range(0, n_in, col_step):
                c1 = min(n_in, c0 + col_step)
                gathered = self.labels[s0:s1, :, src_bins[c0:c1]]
                if contiguous_dst:
                    result[s0:s1, :, dst_start + c0 : dst_start + c1] = gathered
                else:
                    assert dst_cols is not None
                    result[s0:s1, :, dst_cols[c0:c1]] = gathered
        return result

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


_SITE_LABEL_CHUNK_BYTES = 32 << 20  # max transient gather buffer in ComponentPainting.site_labels


@dataclass(frozen=True)
class RelabelMove:
    """One accepted row-suffix relabelling of label continuity.

    atomic_span: index of the atomic span from which rows exchange labels;
    position: bp position of its first site; rows: the two founder rows;
    score_gain_switches: summed marginal log-likelihood gain in median switch-cost units;
    painted_switch_change: signed change of the painted switch total (diagnostic);
    winners, losers: samples whose painted switches fall / rise;
    winners_forward, winners_reverse: directions among switch winners or, when none exist, among
        samples with positive likelihood gain. The decoded path under the labels before the move
        switches from rows[0] to rows[1] at the link, or from rows[1] to rows[0]. A label exchange of two founders'
        rows makes carriers of either founder switch, so both directions are expected; one shared recombinant
        lineage switches one way only, and the panel's founder identity across the link is then not identified
        (``identified`` False: the move is released as identity-ambiguous).
    """

    atomic_span: int = record_field("state")
    position: int = record_field("call", units="bp")
    rows: tuple[int, int] = record_field("call")
    score_gain_switches: float = record_field("state", units="switch")
    painted_switch_change: int = record_field("state", units="switch")
    winners: tuple[int, ...] = record_field("call")
    losers: tuple[int, ...] = record_field("call")
    winners_forward: int = record_field("state", default=0)
    winners_reverse: int = record_field("state", default=0)

    @property
    def identified(self) -> bool:
        """Winners switch in both directions (a label exchange of two founders' carriers)."""
        return self.winners_forward > 0 and self.winners_reverse > 0


@dataclass(frozen=True)
class LabelContinuity:
    """Outcome of label continuity for one component.

    accepted: the painted panel is the relabelled one.
    reason: 'relabelled', 'no_link_or_movable_row', 'no_evidence', 'no_move',
        'trajectory_classes_changed' or 'likelihood_not_improved'.
    link_points: atomic-span boundaries inside the selected sites;
    movable_rows: singleton anchored classes (only these exchange labels);
    switch_unit_nats: median cost of one track change over the bin edges;
    switches_before / switches_after: painted switch totals of the eligible
        samples before and after (after = before unless accepted, absent for a read-state search without trials);
    candidate_checks: charged full-model checks used during the search, including distinct tie peers;
    moves: accepted moves in search order (also when the final check rejects them);
    row_maps: int64[A, K] applied relabelling (span a, new row k carries old
        row row_maps[a, k]), None unless accepted.
    tie_events: candidate rankings decided inside a tie class (``core.ties.TieCounter`` record).
    check_budget_reached: another charged candidate or tie peer would exceed this iteration's budget.
        An undecided class ends the search without applying that repair.
    """

    accepted: bool = record_field("call")
    reason: str = record_field("state")
    link_points: int = record_field("state")
    movable_rows: int = record_field("state")
    switch_unit_nats: float | None = record_field("state", units="nats")
    switches_before: int | None = record_field("state")
    switches_after: int | None = record_field("state")
    candidate_checks: int = record_field("state")
    moves: tuple[RelabelMove, ...] = record_field("state")
    row_maps: NDArray[np.int64] | None = record_field("call")
    tie_events: TieCounts = record_field("diagnostic", default_factory=lambda: TieCounts(()))
    check_budget_reached: bool = record_field("report", default=False)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


# Payload versions of the painting product and its summary: the field defaults, the decoder and the stage's records
# read these (one constant each). Painting 2 (4.30): reset transitions with a destination law, panel-error chain per bp.
# Painting 3 (4.34): the decoded pair path and the top faithful pair masses of every component.
# Painting 4 (4.34): adds held_out_cells, held_out_rows and held_out_routes (leave-one-site-out carriers).
# Painting 5 (4.36): adds published_status and published_member_ids (the calls at the shared release posterior).
# Painting 6 (4.40): adds PaintingBins.window_index mapping every fine bin to its parent Morgan/physical reference window.
PAINTING_SCHEMA = 6
_STAGE_ONE_STATUSES = np.asarray(
    [TrackStatus.SINGLETON_NAMED, TrackStatus.POOLED_EQUIVALENCE, TrackStatus.BACKGROUND,
     TrackStatus.UNANCHORED_TRAJECTORY], dtype=np.uint8,
)
PAINTING_SUMMARY_SCHEMA = 1


@dataclass(frozen=True)
class Painting:
    __payload_custom__: ClassVar[bool] = True
    """Painting product with explicit hoisted row paths and optional emission caches (schema PAINTING_SCHEMA)."""
    schema: int = schema_field(PAINTING_SCHEMA)
    contig: str = record_field("obs")
    sample_ids: tuple[str, ...] = record_field("obs")
    components: tuple[ComponentPainting, ...] = record_field("call")
    label_continuity: tuple[LabelContinuity, ...] = record_field("call")
    parameters: PaintingParameters = record_field("state")
    robustness_epsilon: float = record_field("state", units="probability")
    emission_divisor: float = record_field("state")
    path_divisor: float = record_field("state")
    allele_misread: float = record_field("state", units="probability", default=0.0)

    def published(self) -> Painting:
        """The painting with every component's published calls (ComponentPainting.published_view): what the
        painting outputs, the pair sharing and the founder release read."""
        return replace(self, components=tuple(component.published_view() for component in self.components))


@dataclass(frozen=True)
class ComponentShape:
    """Sizes of one painted component: founders K, classes C, states S = C + 1,
    selected sites, bins B, and whether packed emissions are stored."""

    founders: int = record_field("report")
    classes: int = record_field("report")
    states: int = record_field("report")
    sites: int = record_field("report")
    bins: int = record_field("report")
    packed_emissions: bool = record_field("report")


@dataclass(frozen=True)
class PaintingSummary:
    """Record ``painting/summary``: shapes, eligible sample-component pairs and label continuity;
    released switch intervals (runs of SWITCH_INTERVAL bins per sample track) and their track bins."""

    schema: int = schema_field(PAINTING_SUMMARY_SCHEMA)
    contig: str = record_field("report")
    samples: int = record_field("report")
    components: tuple[ComponentShape, ...] = record_field("report")
    eligible_pairs: int = record_field("report")
    relabel_moves: int = record_field("report")
    switches_before: int = record_field("report")
    switches_after: int = record_field("report")
    robustness_epsilon: float = record_field("report", units="probability")
    emission_divisor: float = record_field("state")
    path_divisor: float = record_field("state")
    switch_intervals: int = record_field("report", default=0)
    interval_track_bins: int = record_field("report", default=0)


def segment_rows(painting: Painting, input_ids: Sequence[str] | None = None) -> list[dict[str, str | int]]:
    """The released painting as segments: one row per sample, component, track and run of bins with
    one release (status, label and candidate rows), in sample, component, track and position order.

    Columns: SampleID, Component, Track (0/1, the painting's gauge: which homologue is track 0 carries no meaning),
    Start, End (bp, [Start, End)), Status (TrackStatus name), Label (the founder row of a SINGLETON_NAMED segment,
    else empty), Rows (candidate founder rows, ';'-joined; component-local). A SWITCH_INTERVAL segment is the bp
    interval where the track switches between its candidate rows; the segments before and after it name the two
    sides. Ineligible samples have no rows. ``input_ids`` (the run's input sample order) orders the samples; default
    the records' order."""
    names = {int(status.value): status.name for status in TrackStatus}
    order = list(range(len(painting.sample_ids)))
    if input_ids is not None:
        position = {str(name): index for index, name in enumerate(input_ids)}
        order.sort(key=lambda sample: position.get(str(painting.sample_ids[sample]), len(position)))
    rows: list[dict[str, str | int]] = []
    for sample in order:
        sample_id = painting.sample_ids[sample]
        for index, component in enumerate(painting.components):
            if not component.eligible[sample] or component.bins.n_bins == 0:
                continue
            edges = component.bins.edges
            n_bins = component.bins.n_bins
            for track in (0, 1):
                status = component.status[sample, track]
                labels = component.labels[sample, track]
                ids = component.member_ids[sample, track]
                changed = np.ones(n_bins, dtype=np.bool_)
                changed[1:] = (status[1:] != status[:-1]) | (labels[1:] != labels[:-1]) | (ids[1:] != ids[:-1])
                starts = np.flatnonzero(changed)
                stops = np.r_[starts[1:], n_bins]
                for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
                    label = int(labels[start])
                    rows.append(
                        dict(
                            SampleID=str(sample_id),
                            Component=index,
                            Track=track,
                            Start=int(edges[start]),
                            End=int(edges[stop]),
                            Status=names[int(status[start])],
                            Label="" if label < 0 else str(label),
                            Rows=";".join(map(str, component.member_sets[ids[start]])),
                        )
                    )
    return rows


@kernel(
    overloads="i8[3]:ro|i16[3]:ro|i32[3]:ro, i64[1]:ro, i16[3]",
    cache=True, parallel=True, nogil=True,
)
def _gather_site_labels(labels, mapped_bins, out):
    """Project bin-level labels [N, 2, B] onto sites [N, 2, L] in one zero-temporary pass (F245)."""
    n_samples = labels.shape[0]
    n_sites = mapped_bins.shape[0]
    for s in prange(n_samples):
        for j in range(n_sites):
            b = mapped_bins[j]
            if b < 0:
                out[s, 0, j] = np.int16(-1)
                out[s, 1, j] = np.int16(-1)
            else:
                out[s, 0, j] = np.int16(labels[s, 0, b])
                out[s, 1, j] = np.int16(labels[s, 1, b])


@kernel(
    overloads="i32[3]:ro, i64[1], i64[1], b[1]:ro, i64[1], i64[1], b[2]:?, i64",
    cache=True, parallel=True, nogil=True,
)
def _carrier_observed_kernel(
    member_ids: NDArray[np.int32],
    set_offsets: NDArray[np.int64],
    set_rows: NDArray[np.int64],
    eligible: NDArray[np.bool_],
    site_bins: NDArray[np.int64],
    site_columns: NDArray[np.int64],
    observed: NDArray[np.bool_],
    n_rows: int,
) -> NDArray[np.bool_]:
    n_samples = member_ids.shape[0]
    n_sites = len(site_bins)
    result = np.zeros((n_rows, n_sites), dtype=np.bool_)
    for site in prange(n_sites):
        bin_index = site_bins[site]
        if bin_index < 0:
            continue
        column = site_columns[site]
        for sample in range(n_samples):
            if not eligible[sample] or not observed[sample, column]:
                continue
            for track in range(2):
                identifier = member_ids[sample, track, bin_index]
                for member in range(set_offsets[identifier], set_offsets[identifier + 1]):
                    row = set_rows[member]
                    if 0 <= row < n_rows:
                        result[row, site] = True
    return result


def painting_to_payload(painting: Painting) -> dict[str, Any]:
    """Encode stored component fields plus separately readable rows and emissions.

    A writer needs every panel reconstructed. Large panel arrays never enter the
    payload; only its painted int32 row path does. No storage calls or mutation.
    """
    rows = []
    for component in painting.components:
        if component.panel is None:
            raise InvariantError("writing painting requires every derived panel")
        rows.append(component.panel.rows)
    return {
        "schema": painting.schema,
        "contig": painting.contig,
        "sample_ids": list(painting.sample_ids),
        "parameters": to_payload(painting.parameters),
        "robustness_epsilon": painting.robustness_epsilon,
        "allele_misread": painting.allele_misread,
        "emission_divisor": painting.emission_divisor,
        "path_divisor": painting.path_divisor,
        "label_continuity": [to_payload(item) for item in painting.label_continuity],
        "components": [to_payload(item) for item in painting.components],
        "rows": rows,
        "packed_emissions": [item.packed_emissions for item in painting.components],
        "genotype_laws": [item.genotype_laws for item in painting.components],
    }


def _painting_float(payload: Mapping[str, Any], name: str) -> float:
    value = payload[name]
    if type(value) not in (int, float):
        raise InputError(f"painting.{name}: expected float, got {type(value).__name__}")
    return float(value)


def painting_from_payload(
    payload: Mapping[str, Any],
    *,
    assembly: tuple[tuple[PreparedPanel, ...], tuple[FounderComponent, ...]] | None = None,
) -> Painting:
    """Decode any of four independent panel/emission routes without I/O.

    The adapter omits rows for the no-panel route and packed_emissions for the
    no-cache route. Supplying assembly requires rows. Component counts must agree.
    Arrays borrow immutable payload buffers for the lifetime of the decoded record.
    """
    require_schema(payload, PAINTING_SCHEMA)
    required = {"schema", "contig", "sample_ids", "parameters", "components", "label_continuity", "robustness_epsilon", "allele_misread", "emission_divisor", "path_divisor"}
    extra = payload.keys() - required - {"rows", "packed_emissions", "genotype_laws"}
    missing = required - payload.keys()
    if missing or extra:
        raise InvariantError(f"painting fields: missing {sorted(missing)}, unknown {sorted(extra)}")
    contig = payload["contig"]
    if type(contig) is not str:
        raise InputError(f"painting.contig: expected str, got {type(contig).__name__}")
    raw_sample_ids = payload["sample_ids"]
    if not isinstance(raw_sample_ids, (list, tuple)) or not all(type(item) is str for item in raw_sample_ids):
        raise InputError("painting.sample_ids: expected sequence of str")
    if not isinstance(payload["parameters"], Mapping):
        raise InputError("painting.parameters: expected mapping")
    for name in ("components", "label_continuity"):
        if not isinstance(payload[name], (list, tuple)):
            raise InputError(f"painting.{name}: expected sequence")
    for name in ("rows", "packed_emissions", "genotype_laws"):
        if name in payload and not isinstance(payload[name], (list, tuple)):
            raise InputError(f"painting.{name}: expected sequence")
    robustness_epsilon = _painting_float(payload, "robustness_epsilon")
    allele_misread = _painting_float(payload, "allele_misread")
    emission_divisor = _painting_float(payload, "emission_divisor")
    path_divisor = _painting_float(payload, "path_divisor")
    count = len(payload["components"])
    if len(payload["label_continuity"]) != count:
        raise InvariantError("painting label-continuity count disagrees with components")
    for name in ("rows", "packed_emissions", "genotype_laws"):
        if name in payload and len(payload[name]) != count:
            raise InvariantError(f"painting {name} count disagrees with components")
    panels: tuple[ComponentPanel | None, ...] = (None,) * count
    if assembly is not None:
        if "rows" not in payload:
            raise InvariantError("reconstructing painting panels requires rows")
        prepared, components = assembly
        if len(components) != count:
            raise InvariantError("assembly component count disagrees with painting")
        panels = materialise_released(
            tuple(replace(component, rows=rows) for component, rows in zip(components, payload["rows"], strict=True)),
            prepared,
        )
    packed = payload.get("packed_emissions", (None,) * count)
    genotypes = payload.get("genotype_laws", (None,) * count)
    from ..science.painting.parameters import PaintingParameters

    return Painting(
        contig=contig,
        sample_ids=tuple(raw_sample_ids),
        parameters=from_payload(PaintingParameters, payload["parameters"]),
        robustness_epsilon=robustness_epsilon,
        allele_misread=allele_misread,
        emission_divisor=emission_divisor,
        path_divisor=path_divisor,
        label_continuity=tuple(from_payload(LabelContinuity, item) for item in payload["label_continuity"]),
        components=tuple(
            from_payload(ComponentPainting, item, derived={"panel": panel, "packed_emissions": cache, "genotype_laws": law})
            for item, panel, cache, law in zip(payload["components"], panels, packed, genotypes, strict=True)
        ),
    )
