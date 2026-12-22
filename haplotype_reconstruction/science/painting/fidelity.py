"""Painting's copying chain with panel errors: class x fidelity track states.

Model (docs/methods/painting.md). A track state is (label, fidelity): the label a trajectory class or BACKGROUND
(state S - 1 of the S labels), the fidelity faithful (0) or panel error (1; anchored classes only). A faithful track
emits its class's calls (two faithful tracks of one class share their latent allele, as in the robust bin emission);
an error track emits as BACKGROUND (alleles from the population frequencies): its row is locally wrong for this
sample, or the sample's haplotype is locally absent from the panel, while the founder label continues.

Per track and bin edge, independently of the other track: the label follows the reset process of painting.transitions
(it resets with probability rho and then copies a label drawn from the destination law pi, BACKGROUND at the
unexplained copy's mass and the classes at equal shares of the rest; it stays on label L with probability
1 - rho (1 - pi_L) and moves into another label L' with rho pi_L'); a label that stays keeps
or changes its fidelity by the two-state chain in base pairs, stationary error share s and total rate lambda per bp:
across an edge of d bp, faithful -> error with probability a = s z and error -> faithful with b = (1 - s) z,
z = 1 - exp(-lambda d) (fidelity_table; a run that keeps its label has mean length 1 / ((1 - s) lambda) bp); a
label that moves draws its fidelity from the chain's stationary law (error with probability s); BACKGROUND
and unanchored classes are always faithful. A panel-error run thus contributes log(1/a) at its entry and log(1/b) at
its exit (besides its duration and label-stay factors) and keeps the founder label, where a label-level model pays two
ancestry changes (an excursion) to escape a locally wrong row. Painted switches are label
changes only.

Emissions are the robust bin emissions, each sample's bin divided by its design effect 1 + (n - 1) r
(painting.emissions.design_effect, PaintingTransitions.site_correlation), the composite-likelihood adjustment of the
per-site product.

The first bin's prior is the chain's stationary law (the destination law over labels, initial_log; an anchored
label's fidelity error with probability s); the mirrored traceback convention decodes the same model backwards (transposed transition,
that prior at its last step).

Track states are ordered: the S faithful states (index = label), then one error state per anchored class in label
order. The pair transition is the product of the two tracks' transitions, so every recursion runs in two stages
(track 1, then track 2), each O(S') per state from per-label sums: O(S'^2) per bin and sample with S' <= 2 S - 1
track states (K = 30: S' <= 61).

Parameters (r, s, lambda, w) are estimated per component by MAP-EM over all its eligible samples (estimate_chain),
where w is BACKGROUND's destination mass (initialised from discovery's unexplained-copy estimate and refined at
painting's bin scale under a Beta(1 + alpha, 1 + alpha) = Beta(3/2, 3/2) log-prior on stationary draws: half-draw
Jeffreys/Krichevsky-Trofimov pseudocount alpha = 0.5, whose MAP mode matches the Beta(1/2, 1/2) posterior mean
(x + 1/2) / (n + 1)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numba import prange

from ...contracts.roles import freeze_record_arrays, record_field
from ...core.errors import InvariantError
from ...core.kernels import kernel, overload_table
from ...core.numerics import ordered_sum
from ..shared.parameters import TRACT_LENGTH_BP, TRACT_SHARE
from . import fidelity_blocks, hmm
from .hmm_core import (
    alloc_chain_outputs,
    build_edge_log_transitions,
    build_em_index,
    build_em_label,
    chain_fb_sample,
    emissions_symmetric,
    format_masses as _format_masses,
    isqrt_stride,
    max_stage,
    prepare_edge_probs,
    select_terminal_state,
    shift_finite_max,
    slice_chain_outputs,
    sqrt_checkpoint_stride,
)
from .parameters import (
    EM_DECREASE_NATS, EM_DECREASE_RELATIVE, ERROR_RATE_BOUNDS, FIDELITY_RATE_STARTS,
    MASS_BOUNDS, MASS_NEWTON_STEPS, MASS_PRIOR_ALPHA, MINIMUM_SWITCH_PROBABILITY, RATE_BOUNDS,
    RESET_RATE_SCAN_POINTS, SHARE_BOUNDS, VITERBI_TIE,
)
from .transitions import destination_law, reset_probabilities, track_transition

@dataclass(frozen=True)
class TrackStates:
    """The track states of a component: label, fidelity and emission label int64[S'] (an error track emits as
    BACKGROUND), and error_of int64[S] (the error state of each label, -1 when it has none)."""

    labels: np.ndarray = record_field("state", axes=("S_prime",), dtype="int64", units="1")
    fidelity: np.ndarray = record_field("state", axes=("S_prime",), dtype="int64", units="1")
    emission: np.ndarray = record_field("state", axes=("S_prime",), dtype="int64", units="1")
    error_of: np.ndarray = record_field("state", axes=("S",), dtype="int64", units="1")

    @property
    def n_track(self) -> int:
        return len(self.labels)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


def track_states(capable: np.ndarray) -> TrackStates:
    """The track states for ``capable`` int[S] (1 = anchored class with an error state; BACKGROUND last, 0)."""
    capable = np.asarray(capable, dtype=np.int64)
    n_labels = len(capable)
    errors = np.flatnonzero(capable)
    labels = np.concatenate((np.arange(n_labels), errors)).astype(np.int64)
    fids = np.concatenate((np.zeros(n_labels), np.ones(len(errors)))).astype(np.int64)
    emission = np.where(fids == 1, n_labels - 1, labels).astype(np.int64)
    error_of = np.full(n_labels, -1, dtype=np.int64)
    error_of[errors] = n_labels + np.arange(len(errors))
    return TrackStates(labels, fids, emission, error_of)


# Per-thread backpointer cap before enabling sqrt(B) checkpointing in GL-route _viterbi_kernel (A36-15).
# At 16 MiB, K=6..12 (<=12.2 MiB) stays direct (stride=1, zero replay overhead, 2x smaller uint16 vs int32),
# while K=30 B=4,000..10,233 checkpoints to 2.2..3.6 MiB/thread (~40x smaller than legacy int32).
VITERBI_CHECKPOINT_TARGET_BYTES = 16 << 20
# Per-thread forward-table cap before enabling sqrt(B) segment checkpointing in scalar _chain_kernel (matching
# read_chain.CHECKPOINT_TARGET_BYTES). Keeps small/medium components direct (stride=1) while cutting K=30 B=4,000..
# 10,233 from ~119..305 MB/thread (~9..23 GB across 76 threads) to ~3.8..6.1 MB/thread.
CHAIN_CHECKPOINT_TARGET_BYTES = 32 << 20


def chain_checkpoint_stride(
    n_bins: int, n_pairs: int, *, target_bytes: int = CHAIN_CHECKPOINT_TARGET_BYTES
) -> int:
    """Checkpoint stride for scalar _chain_kernel's forward table (1 = direct, >1 = sqrt(B) checkpoints)."""
    return sqrt_checkpoint_stride(n_bins, n_pairs * 8, target_bytes)


def viterbi_checkpoint_stride(
    n_bins: int, n_pairs: int, *, target_bytes: int = VITERBI_CHECKPOINT_TARGET_BYTES
) -> int:
    """Checkpoint stride for GL-route _viterbi_kernel (1 = direct uint16 table, >1 = sqrt(B) checkpoints)."""
    return sqrt_checkpoint_stride(n_bins, n_pairs * 2, target_bytes)


def viterbi_working_set_bytes(
    n_track: int, n_bins: int, *, target_bytes: int = VITERBI_CHECKPOINT_TARGET_BYTES
) -> int:
    """Per-thread traceback + checkpoint working-set bytes of GL-route _viterbi_kernel."""
    n_pairs = int(n_track) * int(n_track)
    stride = viterbi_checkpoint_stride(int(n_bins), n_pairs, target_bytes=target_bytes)
    if stride == 1:
        table_bytes = int(n_bins) * n_pairs * 2
    else:
        n_ckpts = (int(n_bins) - 2) // stride + 1
        table_bytes = n_ckpts * n_pairs * 8 + stride * n_pairs * 2
    scratch = (2 * n_pairs + 2 * int(n_track) * int(n_track)) * 8
    return int(table_bytes + scratch)


# Supported layouts for typed stage routes. TrackStates arrays are read-only; per-edge track
# transitions and fidelity tables are normalised to writable C-contiguous float64 at call sites.
_OVERLOADS = overload_table(
    {
        "_structured_emissions": "f64[3], i64[1]:ro, i64",
        "_reversed_structured_emissions": "f64[3], i64[1]:ro, i64",
        "_track_labels": "i32[3], i64[1]:ro, b",
        "_viterbi_step": (
            "f64[3], i64*3, b, i64[1], f64[1], i64[1]:ro, i64[1], f64[1]*3, f64, b,"
            " f64[1]*4, f64[2], i64[2], f64[1], i64[1], b, u16[1]"
        ),
        "_viterbi_sample": "i64, f64[3], i64[1]:ro, f64[1], f64, b*2, i64, b, i64, b, i64, i64[1]*2, f64[2]*3, i32[3]",
        "_viterbi_kernel": "f64[3], i64[1]:ro*3, i64[1], f64[1], f64[3], f64[3], f64, f64, b, b, i64",
        "_chain_kernel": "f64[3], i64[1]:ro*3, i64[1], f64[1], f64[3], f64[3], f64, b[1], b*5, i64",
        "masses_from_pairs": "f64[3], i64[3], i64[3], i32[1], i32[2]",
        "label_errors": "f64[3], i32[3], i32[2]",
        "top_pair_masses": "f64[3], i64, i64",
    }
)


@kernel(overloads=_OVERLOADS["_structured_emissions"], cache=True, parallel=True, nogil=True)
def _structured_emissions(raw, emission_label, n_labels):
    n_samples, _, n_bins = raw.shape
    n_track = len(emission_label)
    out = np.empty((n_samples, n_track * n_track, n_bins))
    for task in prange(n_samples * n_track):
        sample, first = task // n_track, task % n_track
        for second in range(n_track):
            source = emission_label[first] * n_labels + emission_label[second]
            for bin_index in range(n_bins):
                out[sample, first * n_track + second, bin_index] = raw[sample, source, bin_index]
    return out


@kernel(overloads=_OVERLOADS["_reversed_structured_emissions"], cache=True, parallel=True, nogil=True)
def _reversed_structured_emissions(raw, emission_label, n_labels):
    """_structured_emissions of the bin-reversed label emissions, read in place."""
    n_samples, _, n_bins = raw.shape
    n_track = len(emission_label)
    out = np.empty((n_samples, n_track * n_track, n_bins))
    for task in prange(n_samples * n_track):
        sample, first = task // n_track, task % n_track
        for second in range(n_track):
            source = emission_label[first] * n_labels + emission_label[second]
            for bin_index in range(n_bins):
                out[sample, first * n_track + second, bin_index] = raw[sample, source, n_bins - 1 - bin_index]
    return out


def structured_emissions(raw: np.ndarray, tracks: TrackStates, *, reverse: bool = False) -> np.ndarray:
    """float64[N, S'*S', B] pair emissions of the track states from the (tempered) label emissions raw [N, S*S, B];
    ``reverse``: of the bins in reverse order (the mirrored convention), without copying ``raw``."""
    kernel_function = _reversed_structured_emissions if reverse else _structured_emissions
    return kernel_function(np.ascontiguousarray(raw), tracks.emission, len(tracks.error_of))


@kernel(overloads=_OVERLOADS["_track_labels"], cache=True, parallel=True, nogil=True)
def _track_labels(states, labels, reverse):
    """int32[N, 2, B] labels of the Viterbi track states ``states``; ``reverse``: states of the bin-reversed chain
    (the mirrored convention), returned in the original bin order. The same values as labels[states]."""
    n_samples, n_tracks, n_bins = states.shape
    out = np.empty((n_samples, n_tracks, n_bins), dtype=np.int32)
    for sample in prange(n_samples):
        for track in range(n_tracks):
            for bin_index in range(n_bins):
                source = n_bins - 1 - bin_index if reverse else bin_index
                out[sample, track, bin_index] = labels[states[sample, track, source]]
    return out


def fidelity_table(edge_bp: np.ndarray, share: float, rate: float) -> np.ndarray:
    """float64[E, 2, 2] writable: per edge of ``edge_bp`` base pairs, the panel-error chain's exact transition of a
    continuous-time two-state process with stationary error share ``share`` and total rate ``rate`` per bp
    (entry share x rate, exit (1 - share) x rate): with z = 1 - exp(-rate d), faithful -> error share z, error ->
    faithful (1 - share) z. Every edge keeps the stationary law (share) and gaps compose; z is at least
    MINIMUM_SWITCH_PROBABILITY so that a zero-length edge keeps finite logs."""
    z = np.maximum(-np.expm1(-float(rate) * np.asarray(edge_bp, dtype=np.float64)), MINIMUM_SWITCH_PROBABILITY)
    out = np.empty((len(z), 2, 2))
    out[:, 0, 1] = share * z
    out[:, 0, 0] = 1.0 - out[:, 0, 1]
    out[:, 1, 0] = (1.0 - share) * z
    out[:, 1, 1] = 1.0 - out[:, 1, 0]
    return np.ascontiguousarray(out)


def initial_log(tracks: TrackStates, capable: np.ndarray, share: float, destination: np.ndarray) -> np.ndarray:
    """float64[S']: log of the chain's stationary law of a track state: the label's stationary law, which is the reset
    process's destination law ``destination`` float64[S] (painting.transitions.destination_law: BACKGROUND at the
    unexplained copy's mass), times the fidelity given the label, log(1 - share) and log(share) for an anchored
    label's faithful and error states. The first bin's prior (the chain is stationary, so its marginal at either end
    of a component is this law; a uniform law over track states would give the error states as much prior mass as the
    faithful ones, and BACKGROUND as much as a founder). The mirrored Viterbi convention applies it at the original
    first bin, its last step."""
    capable = np.asarray(capable, dtype=np.int64)
    error = float(share)
    with np.errstate(divide="ignore"):
        result = np.log(np.asarray(destination, dtype=np.float64))[tracks.labels]
    anchored = capable[tracks.labels] == 1
    result[anchored & (tracks.fidelity == 0)] += math.log1p(-error)
    result[anchored & (tracks.fidelity == 1)] += math.log(error)
    return result


@kernel(overloads=_OVERLOADS["_viterbi_step"], cache=True, inline="always", nogil=True)
def _viterbi_step(
    emissions,
    sample,
    src_bin,
    n_labels,
    compact,
    em_label,
    em_bin,
    labels,
    other_of,
    move_v,
    stay_s,
    stay_f,
    tie,
    reverse,
    previous,
    current,
    column,
    adjusted,
    stage_value,
    stage_index,
    out_value,
    out_index,
    write_back,
    back_row,
):
    """Single GL-route Viterbi transition+emission step shared by forward sweep and checkpoint replay."""
    n = len(labels)
    if compact:
        for q in range(n_labels * n_labels):
            em_bin[q] = emissions[sample, q, src_bin]
    for y2 in range(n):
        for y1 in range(n):
            column[y1] = previous[y1 * n + y2]
        max_stage(
            column, labels, other_of, move_v, stay_s, stay_f, tie, reverse, reverse,
            adjusted, out_value, out_index,
        )
        for z1 in range(n):
            stage_value[z1, y2] = out_value[z1]
            stage_index[z1, y2] = out_index[z1]
    c_max = -np.inf
    for z1 in range(n):
        for y2 in range(n):
            column[y2] = stage_value[z1, y2]
        max_stage(
            column, labels, other_of, move_v, stay_s, stay_f, tie, reverse, reverse,
            adjusted, out_value, out_index,
        )
        e1 = em_label[z1] * n_labels
        for z2 in range(n):
            y2 = out_index[z2]
            state = z1 * n + z2
            em_val = em_bin[e1 + em_label[z2]] if compact else emissions[sample, state, src_bin]
            val = out_value[z2] + em_val
            current[state] = val
            if val > c_max:
                c_max = val
            if write_back:
                back_row[state] = np.uint16(stage_index[z1, y2] * n + y2)
    if math.isfinite(c_max):
        current -= c_max
    previous[:] = current


@kernel(overloads=_OVERLOADS["_viterbi_sample"], cache=True, nogil=True)
def _viterbi_sample(
    sample, emissions, labels, initial, tie, reverse, reverse_bins,
    stride, use_ckpt, n_ckpts, compact, n_labels,
    em_label, other_of, move_vec_all, stay_self_all, stay_flip, result,
):
    _, _, n_bins = emissions.shape
    n = len(labels)
    n_pairs = n * n
    n_labels_i64 = np.int64(n_labels)
    if use_ckpt:
        back = np.empty((0, 0), dtype=np.uint16)
        ckpt_prev = np.empty((n_ckpts, n_pairs), dtype=np.float64)
        seg_back = np.empty((stride, n_pairs), dtype=np.uint16)
    else:
        back = np.empty((n_bins, n_pairs), dtype=np.uint16)
        ckpt_prev = np.empty((0, 0), dtype=np.float64)
        seg_back = np.empty((0, 0), dtype=np.uint16)
    dummy_back = np.empty(0, dtype=np.uint16)
    previous = np.empty(n_pairs)
    em_bin = np.empty(n_labels * n_labels if compact else 0)
    src0 = n_bins - 1 if reverse_bins else 0
    if compact:
        for q in range(n_labels * n_labels):
            em_bin[q] = emissions[sample, q, src0]
    for first in range(n):
        e1 = em_label[first] * n_labels
        init1 = initial[first]
        for second in range(n):
            state = first * n + second
            val = em_bin[e1 + em_label[second]] if compact else emissions[sample, state, src0]
            if not reverse:
                val += init1 + initial[second]
            previous[state] = val
    shift_finite_max(previous)
    if use_ckpt:
        for p in range(n_pairs):
            ckpt_prev[0, p] = previous[p]
    column = np.empty(n)
    adjusted = np.empty(n)
    stage_value = np.empty((n, n))
    stage_index = np.empty((n, n), dtype=np.int64)
    out_value = np.empty(n)
    out_index = np.empty(n, dtype=np.int64)
    current = np.empty(n_pairs)
    sample_i64 = np.int64(sample)
    for bin_index in range(1, n_bins):
        src_bin = n_bins - 1 - bin_index if reverse_bins else bin_index
        edge = bin_index - 1
        _viterbi_step(
            emissions, sample_i64, np.int64(src_bin), n_labels_i64, compact, em_label, em_bin,
            labels, other_of, move_vec_all[edge], stay_self_all[edge], stay_flip[edge], tie, reverse,
            previous, current, column, adjusted, stage_value, stage_index, out_value, out_index,
            not use_ckpt, dummy_back if use_ckpt else back[bin_index],
        )
        if use_ckpt and bin_index < n_bins - 1 and bin_index % stride == 0:
            ci = bin_index // stride
            for p in range(n_pairs):
                ckpt_prev[ci, p] = previous[p]
    state = select_terminal_state(previous, initial, n, tie, reverse, False)
    result[sample, 0, n_bins - 1] = state // n
    result[sample, 1, n_bins - 1] = state % n
    if not use_ckpt:
        for bin_index in range(n_bins - 1, 0, -1):
            state = int(back[bin_index, state])
            result[sample, 0, bin_index - 1] = state // n
            result[sample, 1, bin_index - 1] = state % n
    else:
        for seg in range(n_ckpts - 1, -1, -1):
            seg_start = seg * stride
            seg_stop = min(seg_start + stride, n_bins - 1)
            for p in range(n_pairs):
                previous[p] = ckpt_prev[seg, p]
            for bin_index in range(seg_start + 1, seg_stop + 1):
                src_bin = n_bins - 1 - bin_index if reverse_bins else bin_index
                edge = bin_index - 1
                _viterbi_step(
                    emissions, sample_i64, np.int64(src_bin), n_labels_i64, compact, em_label, em_bin,
                    labels, other_of, move_vec_all[edge], stay_self_all[edge], stay_flip[edge], tie, reverse,
                    previous, current, column, adjusted, stage_value, stage_index, out_value, out_index,
                    True, seg_back[bin_index - seg_start - 1],
                )
            for bin_index in range(seg_stop, seg_start, -1):
                state = int(seg_back[bin_index - seg_start - 1, state])
                result[sample, 0, bin_index - 1] = state // n
                result[sample, 1, bin_index - 1] = state % n

@kernel(overloads=_OVERLOADS["_viterbi_kernel"], cache=True, parallel=True, nogil=True)
def _viterbi_kernel(
    emissions,
    labels,
    fids,
    error_of,
    capable,
    initial,
    transition,
    fidelity_edges,
    share,
    tie,
    reverse,
    reverse_bins,
    checkpoint_stride,
):
    """Exact scalar max-product recursion via ``hmm_core`` rank-1+diagonal transitions, uint16 backpointers, and
    optional sqrt(B) checkpointing (``checkpoint_stride``: 0 = auto, 1 = direct, >1 = checkpoint stride). Accepts
    expanded ``[N, S'*S', B]`` or compact ``[N, S*S, B]`` emissions; ``reverse_bins`` reads bins backwards in place.
    Kept distinct from ``read_chain._read_viterbi_kernel`` to avoid candidate-feature and suffix-splice overhead."""
    n_samples, em_width, n_bins = emissions.shape
    n = len(labels)
    n_labels = len(capable)
    n_pairs = n * n
    result = np.empty((n_samples, 2, n_bins), dtype=np.int32)
    if n_bins == 0 or n_samples == 0:
        return result
    if n_pairs > 65535:
        raise ValueError("fidelity._viterbi_kernel uint16 backpointers support <= 65535 track pairs")
    stride = (
        np.int64(checkpoint_stride)
        if checkpoint_stride > 0
        else isqrt_stride(n_bins, n_pairs * 2, VITERBI_CHECKPOINT_TARGET_BYTES)
    )
    use_ckpt = stride > 1 and n_bins > 2
    n_ckpts = (n_bins - 2) // stride + 1 if use_ckpt else np.int64(0)
    compact = em_width != n_pairs
    em_label = build_em_label(labels, fids, n_labels)
    other_of, move_vec_all, stay_self_all, stay_flip_all = build_edge_log_transitions(
        labels, fids, error_of, capable, transition, fidelity_edges, share, 1, 1 if reverse else 0,
    )
    stay_flip = stay_flip_all[0]
    n_labels_i64 = np.int64(n_labels)
    for sample in prange(n_samples):
        _viterbi_sample(
            np.int64(sample), emissions, labels, initial, tie, reverse, reverse_bins,
            stride, use_ckpt, n_ckpts, compact, n_labels_i64,
            em_label, other_of, move_vec_all, stay_self_all, stay_flip, result,
        )
    return result


def viterbi_track_states(
    emissions: np.ndarray,
    tracks: TrackStates,
    capable: np.ndarray,
    transition: np.ndarray,
    fidelity_edges: np.ndarray,
    share: float,
    destination: np.ndarray,
    *,
    tie: float = VITERBI_TIE,
    checkpoint_stride: int | None = None,
) -> np.ndarray:
    """Default-convention track indices; label_paths owns mirrored expansion."""
    capable = np.require(capable, dtype=np.int64, requirements=("C", "W"))
    n_pairs = tracks.n_track * tracks.n_track
    if n_pairs > 65535:
        raise ValueError(f"viterbi_track_states uint16 backpointers support <= 65535 track pairs; got {n_pairs}")
    stride = (
        viterbi_checkpoint_stride(emissions.shape[2], n_pairs)
        if checkpoint_stride is None
        else max(1, int(checkpoint_stride))
    )
    arguments = (tracks.labels, tracks.fidelity, tracks.error_of, capable,
                 initial_log(tracks, capable, share, destination))
    return _viterbi_kernel(
        np.require(emissions, dtype=np.float64, requirements=("C", "W")), *arguments,
        np.require(transition, dtype=np.float64, requirements=("C", "W")),
        np.require(fidelity_edges, dtype=np.float64, requirements=("C", "W")),
        float(share), float(tie), False, False, np.int64(stride),
    )


@kernel(overloads=_OVERLOADS["_chain_kernel"], cache=True, parallel=True, nogil=True)
def _chain_kernel(
    emissions, labels, fids, error_of, capable, initial, transition, fidelity_edges, share, eligible, want_masses,
    emission_masses, label_masses, bin_likelihood, need_stats, checkpoint_stride,
):
    """Exact scalar scaled forward-backward via ``hmm_core.chain_fb_sample`` (compile-time R = 1 specialisation).

    ``checkpoint_stride``: 0 = auto via ``CHAIN_CHECKPOINT_TARGET_BYTES``, 1 = direct, >1 = sqrt(B) segment stride.
    """
    n_samples, em_width, n_bins = emissions.shape
    n = len(labels)
    n_labels = len(capable)
    outputs = alloc_chain_outputs(
        n_samples, n_labels, n_bins, want_masses, emission_masses, label_masses, bin_likelihood, need_stats,
    )
    if n_bins == 0 or n_samples == 0:
        return outputs
    em_compact, em_label, em_idx = build_em_index(em_width, n * n, labels, fids, n_labels)
    stationary, stays, moves, fidelities = prepare_edge_probs(transition, fidelity_edges, share)
    em_pack = (emissions, np.bool_(em_compact), em_label, em_idx)
    empty_i64 = np.empty(0, dtype=np.int64)
    read_pack = (
        np.empty((0, 0, 0, 0, 0), dtype=np.float32), np.empty((0, 0, 0), dtype=np.float64),
        empty_i64, np.empty(0, dtype=np.bool_), empty_i64, np.empty((0, 0), dtype=np.float64),
    )
    model_pack = (labels, fids, error_of, capable, initial, stays, moves, fidelities, stationary)
    need_backward = need_stats or want_masses or label_masses or emission_masses
    n_pairs = n * n
    if need_backward and n_bins > 2:
        stride = (
            np.int64(checkpoint_stride)
            if checkpoint_stride > 0
            else isqrt_stride(n_bins, n_pairs * 8, CHAIN_CHECKPOINT_TARGET_BYTES)
        )
        if stride >= n_bins:
            stride = np.int64(1)
    else:
        stride = np.int64(1)
    use_ckpt = np.bool_(need_backward and stride > 1)
    n_ckpts = np.int64((n_bins + stride - 1) // stride) if use_ckpt else np.int64(0)
    seg_alloc = np.int64(stride + 1 if use_ckpt else n_bins) if need_backward else np.int64(1)
    for sample in prange(n_samples):
        if not eligible[sample]:
            continue
        sym = np.bool_(emissions_symmetric(emissions, sample, n, n_labels, n_bins, em_compact, 0.0))
        chain_fb_sample(
            np.int64(sample), em_pack, read_pack, model_pack, outputs,
            want_masses, emission_masses, label_masses, bin_likelihood, need_stats,
            stride, use_ckpt, n_ckpts, seg_alloc, sym, 1, False,
        )
    return outputs


def chain_statistics(
    emissions: np.ndarray,
    tracks: TrackStates,
    capable: np.ndarray,
    transition: np.ndarray,
    fidelity_edges: np.ndarray,
    share: float,
    eligible: np.ndarray,
    destination: np.ndarray,
    *,
    want_masses: bool = False,
    emission_masses: bool = False,
    label_masses: bool = False,
    bin_likelihood: bool = False,
    stays: bool = False,
    need_stats: bool = True,
    slice_major: bool = False,
    checkpoint_stride: int | None = None,
):
    """(label changes float64[N, B - 1], error-run starts [N, B - 1], ends [N, B - 1], kept faithful [N, B - 1], kept
    error [N, B - 1], moves into an anchored error state [N] and faithful state [N], first-bin anchored tracks in error [N] and faithful [N],
    log-likelihood [N], faithful label-pair masses [N, S*S, B]) of the structured or compact raw
    emissions (see _chain_kernel). With emission_masses=True the masses output instead carries normalized
    emission-label masses, mapping each error track separately to BACKGROUND. With label_masses=True (and
    want_masses) the masses output has S*S more rows: every label pair's mass summed over all fidelity states (ADVICE2
    11.1). With ``slice_major=True``, the masses output keeps its native 4D C-contiguous slice layout
    ``[n_slices, N, S*S, B]`` with zero copy. With bin_likelihood=True a twelfth output follows: the log-likelihood's
    per-bin terms [N, B] (the calibration's material units, ADVICE2 11.2). ``transition`` float64[B - 1, 2, S]: per edge
    the stay and move-into probabilities of every label (painting.transitions.track_transition); ``fidelity_edges``
    float64[B - 1, 2, 2] the panel-error chain's transition per edge (fidelity_table) and ``share`` its stationary error
    share. With stays=True two outputs follow: expected tracks staying on BACKGROUND per edge [N, B - 1] (for
    rate_update and mass_update) and expected BACKGROUND tracks per bin [N, B] (for mass_update; zero-length axis 0 when
    need_stats=False). With need_stats=False only log-likelihoods and requested posteriors are computed (skips Track 2
    backward contractions)."""
    capable = np.require(capable, dtype=np.int64, requirements=("C", "W"))
    n_labels = len(capable)
    n_classes = n_labels - 1
    if (
        not want_masses
        and not emission_masses
        and not label_masses
        and not bin_likelihood
        and need_stats
        and checkpoint_stride is None
        and n_classes > 0
        and np.all(capable[:-1])
        and not capable[-1]
    ):
        raw_c = np.require(emissions, dtype=np.float64, requirements=("C", "W"))
        trans_c = np.require(transition, dtype=np.float64, requirements=("C", "W"))
        fid_c = np.require(fidelity_edges, dtype=np.float64, requirements=("C", "W"))
        dest_c = np.require(destination, dtype=np.float64, requirements=("C", "W"))
        if fidelity_blocks.safe_geometry(trans_c, fid_c, float(share), dest_c):
            direct = fidelity_blocks.direct_statistics(
                raw_c, trans_c, fid_c, float(share),
                np.require(eligible, dtype=np.bool_, requirements=("C", "W")),
                dest_c,
            )
            if direct is not None:
                n_bins = raw_c.shape[2]
                empty_m = (
                    np.zeros((0, 0, n_labels * n_labels, n_bins), dtype=np.float64)
                    if slice_major
                    else np.zeros((0, 0, n_bins), dtype=np.float64)
                )
                base = (*direct[:10], empty_m)
                return base + (direct[10], direct[11]) if stays else base
    stride = (
        chain_checkpoint_stride(emissions.shape[2], tracks.n_track * tracks.n_track)
        if checkpoint_stride is None
        else max(1, int(checkpoint_stride))
    )
    result = _chain_kernel(
        np.require(emissions, dtype=np.float64, requirements=("C", "W")),
        tracks.labels,
        tracks.fidelity,
        tracks.error_of,
        capable,
        initial_log(tracks, capable, share, destination),
        np.require(transition, dtype=np.float64, requirements=("C", "W")),
        np.require(fidelity_edges, dtype=np.float64, requirements=("C", "W")),
        float(share),
        np.require(eligible, dtype=np.bool_, requirements=("C", "W")),
        bool(want_masses),
        bool(emission_masses),
        bool(label_masses),
        bool(bin_likelihood),
        bool(need_stats),
        np.int64(stride),
    )
    masses = _format_masses(result[10], slice_major=bool(slice_major))
    return slice_chain_outputs(result, masses, bin_likelihood=bool(bin_likelihood), stays=bool(stays))


@kernel(overloads=_OVERLOADS["masses_from_pairs"], cache=True, parallel=True, nogil=True)
def masses_from_pairs(faithful_mass, masks, other_masks, public_ids, local_keys):
    """qF and qAF float64[N,B], preserving the native first/second state summation.

    Both tracks must be faithful; retain the smaller mass of the two conventions.
    Unread qV/qA arrays and their additions are absent.
    """
    n_samples, n_pairs, n_bins = faithful_mass.shape
    n_states = public_ids.shape[0]
    qf = np.zeros((n_samples, n_bins))
    qaf = np.zeros((n_samples, n_bins))
    for task in prange(n_samples * n_bins):
        sample, bin_index = task // n_bins, task % n_bins
        m0a, m0b = masks[sample, 0, bin_index], masks[sample, 1, bin_index]
        m1a, m1b = other_masks[sample, 0, bin_index], other_masks[sample, 1, bin_index]
        n_dec = 1 if ((m0a == m1a and m0b == m1b) or (m0a == m1b and m0b == m1a)) else 2
        for decoding in range(n_dec):
            mask_first = m0a if decoding == 0 else m1a
            mask_second = m0b if decoding == 0 else m1b
            pf = np.int64(0)
            ps = np.int64(0)
            lf = np.int64(0)
            ls = np.int64(0)
            for state in range(n_states):
                if (mask_first >> state) & 1:
                    pf |= np.int64(1) << public_ids[state]
                    lf |= np.int64(1) << local_keys[bin_index, state]
                if (mask_second >> state) & 1:
                    ps |= np.int64(1) << public_ids[state]
                    ls |= np.int64(1) << local_keys[bin_index, state]
            f = 0.0
            af = 0.0
            for first in range(n_states):
                a1 = public_ids[first]
                k1 = local_keys[bin_index, first]
                for second in range(n_states):
                    faithful = faithful_mass[sample, first * n_states + second, bin_index]
                    a2 = public_ids[second]
                    if (((pf >> a1) & 1) and ((ps >> a2) & 1)) or (((ps >> a1) & 1) and ((pf >> a2) & 1)):
                        f += faithful
                    k2 = local_keys[bin_index, second]
                    if (((lf >> k1) & 1) and ((ls >> k2) & 1)) or (((ls >> k1) & 1) and ((lf >> k2) & 1)):
                        af += faithful
            f = min(1.0, max(0.0, f))
            af = min(1.0, max(0.0, af))
            if decoding == 0:
                qf[sample, bin_index] = f
                qaf[sample, bin_index] = af
            else:
                qf[sample, bin_index] = min(qf[sample, bin_index], f)
                qaf[sample, bin_index] = min(qaf[sample, bin_index], af)
    return qf, qaf


@kernel(overloads=_OVERLOADS["top_pair_masses"], cache=True, parallel=True, nogil=True)
def top_pair_masses(faithful_mass, n_states, k):
    """(states uint8 [N, B, k, 2], masses float32 [N, B, k]): per sample and bin the k largest posterior masses of
    unordered label pairs (first <= second) with both tracks copying faithfully, from ``faithful_mass`` [N, S*S, B]
    (the ordered pair and its swap summed: the masses qF reads), in decreasing mass, equal masses in (first, second)
    order. Retained masses near the dropped (k + 1)-th pair mass ``m_next`` are smoothly C^1 tapered to zero over
    ``[m_next, 1.25 * m_next]`` so swapping ranks k and k + 1 causes zero jump in stored pair masses, contamination
    laws, or refit carrier weights (D08-13); when ``m_next <= 0`` (all positive pairs fit) every mass is untouched.
    1 - their sum is the remainder (other pairs and every state with a panel-error track). Slots beyond the
    S (S + 1) / 2 pairs hold pair (0, 0) at mass 0. Single pass per (sample, bin), parallel over both."""
    n_samples, _, n_bins = faithful_mass.shape
    states = np.zeros((n_samples, n_bins, k, 2), dtype=np.uint8)
    masses = np.zeros((n_samples, n_bins, k), dtype=np.float32)
    if k <= 0 or n_bins == 0 or n_samples == 0:
        return states, masses
    if k <= 4:
        for task in prange(n_samples * n_bins):
            sample, bin_index = task // n_bins, task % n_bins
            m0 = m1 = m2 = m3 = m4 = -1.0
            f0 = f1 = f2 = f3 = 0
            s0 = s1 = s2 = s3 = 0
            for first in range(n_states):
                row_f = first * n_states
                for second in range(first, n_states):
                    m = faithful_mass[sample, row_f + second, bin_index]
                    if second != first:
                        m += faithful_mass[sample, second * n_states + first, bin_index]
                    if m > m4:
                        if m > m0:
                            m4 = m3
                            m3, f3, s3 = m2, f2, s2
                            m2, f2, s2 = m1, f1, s1
                            m1, f1, s1 = m0, f0, s0
                            m0, f0, s0 = m, first, second
                        elif m > m1:
                            m4 = m3
                            m3, f3, s3 = m2, f2, s2
                            m2, f2, s2 = m1, f1, s1
                            m1, f1, s1 = m, first, second
                        elif m > m2:
                            m4 = m3
                            m3, f3, s3 = m2, f2, s2
                            m2, f2, s2 = m, first, second
                        elif m > m3:
                            m4 = m3
                            m3, f3, s3 = m, first, second
                        else:
                            m4 = m
            m_next = m1 if k == 1 else (m2 if k == 2 else (m3 if k == 3 else m4))
            taper = m_next > 0.0
            inv_band = (4.0 / m_next) if taper else 0.0
            if k >= 1 and m0 >= 0.0:
                states[sample, bin_index, 0, 0] = f0
                states[sample, bin_index, 0, 1] = s0
                eff = m0
                if taper:
                    t = (m0 - m_next) * inv_band
                    if t <= 0.0:
                        eff = 0.0
                    elif t < 1.0:
                        eff = m0 * (t * t * (3.0 - 2.0 * t))
                masses[sample, bin_index, 0] = min(1.0, max(0.0, eff))
            if k >= 2 and m1 >= 0.0:
                states[sample, bin_index, 1, 0] = f1
                states[sample, bin_index, 1, 1] = s1
                eff = m1
                if taper:
                    t = (m1 - m_next) * inv_band
                    if t <= 0.0:
                        eff = 0.0
                    elif t < 1.0:
                        eff = m1 * (t * t * (3.0 - 2.0 * t))
                masses[sample, bin_index, 1] = min(1.0, max(0.0, eff))
            if k >= 3 and m2 >= 0.0:
                states[sample, bin_index, 2, 0] = f2
                states[sample, bin_index, 2, 1] = s2
                eff = m2
                if taper:
                    t = (m2 - m_next) * inv_band
                    if t <= 0.0:
                        eff = 0.0
                    elif t < 1.0:
                        eff = m2 * (t * t * (3.0 - 2.0 * t))
                masses[sample, bin_index, 2] = min(1.0, max(0.0, eff))
            if k >= 4 and m3 >= 0.0:
                states[sample, bin_index, 3, 0] = f3
                states[sample, bin_index, 3, 1] = s3
                eff = m3
                if taper:
                    t = (m3 - m_next) * inv_band
                    if t <= 0.0:
                        eff = 0.0
                    elif t < 1.0:
                        eff = m3 * (t * t * (3.0 - 2.0 * t))
                masses[sample, bin_index, 3] = min(1.0, max(0.0, eff))
        return states, masses
    kp1 = k + 1
    for task in prange(n_samples * n_bins):
        sample, bin_index = task // n_bins, task % n_bins
        top_m = np.full(kp1, -1.0, dtype=np.float64)
        top_f = np.zeros(kp1, dtype=np.uint8)
        top_s = np.zeros(kp1, dtype=np.uint8)
        for first in range(n_states):
            row_f = first * n_states
            for second in range(first, n_states):
                m = faithful_mass[sample, row_f + second, bin_index]
                if second != first:
                    m += faithful_mass[sample, second * n_states + first, bin_index]
                if m > top_m[k]:
                    pos = k
                    while pos > 0 and m > top_m[pos - 1]:
                        top_m[pos] = top_m[pos - 1]
                        top_f[pos] = top_f[pos - 1]
                        top_s[pos] = top_s[pos - 1]
                        pos -= 1
                    top_m[pos] = m
                    top_f[pos] = first
                    top_s[pos] = second
        m_next = top_m[k]
        taper = m_next > 0.0
        inv_band = (4.0 / m_next) if taper else 0.0
        for slot in range(k):
            if top_m[slot] >= 0.0:
                states[sample, bin_index, slot, 0] = top_f[slot]
                states[sample, bin_index, slot, 1] = top_s[slot]
                eff = top_m[slot]
                if taper:
                    t = (eff - m_next) * inv_band
                    if t <= 0.0:
                        eff = 0.0
                    elif t < 1.0:
                        eff = eff * (t * t * (3.0 - 2.0 * t))
                masses[sample, bin_index, slot] = min(1.0, max(0.0, eff))
    return states, masses


@kernel(overloads=_OVERLOADS["label_errors"], cache=True, parallel=True, nogil=True)
def label_errors(label_mass, paths, local_keys):
    """(u float64 [N, B], v float64 [N, 2, B]): the label-error statistic of the released labels ``paths`` (ADVICE2
    11.1), from ``label_mass`` [N, S*S, B] the posterior mass of every ordered label pair summed over all fidelity
    states (an error track keeps its label). With c_0, c_1 the released labels' local classes in a bin:
    u = 1 - mass of pairs whose classes are the multiset {c_0, c_1} (the released pair is wrong); for c_0 != c_1,
    v_t = 1 - mass of pairs carrying c_t (track t's label is wrong); for c_0 == c_1 = c, v_0 = v_1 = 1 - (1/2) sum of
    mass x min(copies of c, 2) (the expected share of the two released copies that are wrong: dosage-aware).
    Independent bins (parallel over sample and bin)."""
    n_samples, n_pairs, n_bins = label_mass.shape
    n_labels = local_keys.shape[1]
    u = np.empty((n_samples, n_bins))
    v = np.empty((n_samples, 2, n_bins))
    for task in prange(n_samples * n_bins):
        sample, b = task // n_bins, task % n_bins
        c0 = local_keys[b, paths[sample, 0, b]]
        c1 = local_keys[b, paths[sample, 1, b]]
        total = 0.0
        pair = 0.0
        first = 0.0
        second = 0.0
        dose = 0.0
        for i in range(n_labels):
            k1 = local_keys[b, i]
            for j in range(n_labels):
                m = label_mass[sample, i * n_labels + j, b]
                if m == 0.0:
                    continue
                k2 = local_keys[b, j]
                total += m
                if (k1 == c0 and k2 == c1) or (k1 == c1 and k2 == c0):
                    pair += m
                if c0 != c1:
                    if k1 == c0 or k2 == c0:
                        first += m
                    if k1 == c1 or k2 == c1:
                        second += m
                else:
                    dose += m * ((1.0 if k1 == c0 else 0.0) + (1.0 if k2 == c0 else 0.0))
        if total <= 0.0:
            u[sample, b] = np.nan
            v[sample, 0, b] = np.nan
            v[sample, 1, b] = np.nan
            continue
        u[sample, b] = min(1.0, max(0.0, 1.0 - pair / total))
        if c0 != c1:
            v[sample, 0, b] = min(1.0, max(0.0, 1.0 - first / total))
            v[sample, 1, b] = min(1.0, max(0.0, 1.0 - second / total))
        else:
            v[sample, 0, b] = min(1.0, max(0.0, 1.0 - 0.5 * dose / total))
            v[sample, 1, b] = v[sample, 0, b]
    return u, v


# ---------------------------------------------------------------------------------------------- the copying model


@dataclass(frozen=True)
class ChainModel:
    """A component's copying model: reset rate r (per Morgan per track) with its destination law over the labels
    (``destination``, also the labels' stationary law and so the first bin's label prior); the panel-error chain's stationary error share
    and total rate per bp (a run starts at share x rate and ends at (1 - share) x rate per bp); the emissions' site
    correlation (the design effect's); per edge the track transition float64[B - 1, 2, S] (the stay and move-into
    probabilities of every label, painting.transitions.track_transition, BACKGROUND at the unexplained copy's mass)
    and the panel-error chain's transition float64[B - 1, 2, 2] (fidelity_table, from the edge's length in bp); and
    the EM trajectory ((r, share, error rate, objective) after each update, unrounded; the objective is the exact MAP
    objective — the log-likelihood of the tempered emissions plus the Beta(1 + alpha, 1 + alpha) = Beta(3/2, 3/2)
    log-prior on BACKGROUND mass when estimated — under the values before that update)."""

    rate: float = record_field("state", axes=(), dtype="float64", units="per Morgan")
    share: float = record_field("state", axes=(), dtype="float64", units="probability")
    error_rate: float = record_field("state", axes=(), dtype="float64", units="per bp")
    site_correlation: float = record_field("state", axes=(), dtype="float64", units="1")
    transition: np.ndarray = record_field("state", axes=("B_minus_1", "2", "S"), dtype="float64", units="probability")
    fidelity: np.ndarray = record_field("state", axes=("B_minus_1", "2", "2"), dtype="float64", units="probability")
    destination: np.ndarray = record_field("state", axes=("S",), dtype="float64", units="probability")
    trajectory: tuple[tuple[float, float, float, float], ...] = record_field(
        "diagnostic", axes=(), dtype="tuple[tuple[float, float, float, float]]", units="nats", default=()
    )
    fitted_log_likelihood: float = record_field(
        "diagnostic", axes=(), dtype="float64", units="nats", default=float("nan"), kw_only=True
    )
    """The log-likelihood of the tempered emissions at the returned (rounded) values, one pass after the last update
    (estimate_chain with final_likelihood; NaN otherwise): the calibration's support curve of the eight-update fit is
    evaluated at the fit it returns, not before its last update (ADVICE2 14.1 item 6)."""
    fitted_sample_log_likelihood: np.ndarray | None = record_field(
        "diagnostic", axes=("N",), dtype="float64", units="nats", default=None, kw_only=True
    )
    """Its per-sample terms (0 for an ineligible sample), the same pass: A11's per-sample rates (ADVICE2 14.1 item 9)."""
    fitted_bin_log_likelihood: np.ndarray | None = record_field(
        "diagnostic", axes=("B",), dtype="float64", units="nats", default=None, kw_only=True
    )
    """Its per-bin terms summed over the samples, the same pass: bin b's term is log P(x_b | x_1..x_b-1), the log
    normaliser of the scaled forward step, so the terms of a stretch of bins are that stretch's share of the
    likelihood (the calibration's material units, ADVICE2 11.2). Each bin's sum over the samples is correctly rounded
    (ordered_sum), the same on any sample batch; the bins together give fitted_log_likelihood up to rounding. None
    without final_likelihood."""
    fitted_counts: tuple[float, ...] = record_field(
        "diagnostic", axes=(), dtype="tuple[float, float, float]", units="1", default=(), kw_only=True
    )
    """The same pass's expected (label changes, anchored track-bins in a faithful state, anchored track-bins in an error
    state), summed over the eligible samples' tracks: the regime of the returned fit, so that a change of regime
    between the calibration's candidate outlier rates is visible (ADVICE2 11.2: per-rate switch counts and error-track
    occupancy; error occupancy = error bins / (faithful + error bins), among anchored track-bins). A bin is counted by
    the transition that reaches it (kept, started or ended on the same label, or a move into the state) or as the first
    bin. Empty without final_likelihood."""

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    @property
    def mass(self) -> float:
        """BACKGROUND's destination mass (the last label's): the component's MAP-EM estimate of the unexplained
        copy's mass (initialised from discovery's contig estimate); 1 for a component with BACKGROUND alone
        (destination_law gives [1] at any mass)."""
        return float(self.destination[-1])


def _round_log(value: float, step: float, low: float, high: float) -> float:
    value = min(high, max(low, float(value)))
    return float(min(high, max(low, math.exp(round(math.log(value) / step) * step))))


def _mass_log_prior(mass: float, n_classes: int, prior_alpha: float = MASS_PRIOR_ALPHA) -> float:
    """Beta(1 + alpha, 1 + alpha) log-prior (up to constant) on BACKGROUND destination mass w: for alpha =
    MASS_PRIOR_ALPHA = 0.5, this is Beta(3/2, 3/2) (half-draw Jeffreys/Krichevsky-Trofimov pseudocount alpha = 0.5,
    whose MAP mode matches the Beta(1/2, 1/2) posterior mean (x + 1/2) / (n + 1))."""
    if int(n_classes) < 1 or prior_alpha <= 0.0:
        return 0.0
    w = float(mass)
    if not (0.0 < w < 1.0):
        raise ValueError(f"BACKGROUND destination mass must lie in (0, 1); got {w!r}")
    return float(prior_alpha * (math.log(w) + math.log1p(-w)))


def _mass_objective_rho(
    mass: float,
    bg_draws: float,
    class_draws: float,
    bg_stays: np.ndarray,
    class_stays: np.ndarray,
    rho: np.ndarray,
    n_classes: int,
    prior_alpha: float,
) -> float:
    w = float(mass)
    if not (0.0 < w < 1.0) or int(n_classes) < 1:
        return -math.inf
    c = float(n_classes)
    val = (float(bg_draws) + prior_alpha) * math.log(w) + (float(class_draws) + prior_alpha) * math.log1p(-w)
    if len(rho) > 0:
        stay_b = np.log1p(-rho * (1.0 - w))
        stay_c = np.log1p(-rho * (1.0 - (1.0 - w) / c))
        val += ordered_sum(bg_stays * stay_b + class_stays * stay_c)
    return float(val)


def mass_update(
    bg_draws: float,
    class_draws: float,
    bg_stays: np.ndarray,
    class_stays: np.ndarray,
    morgans: np.ndarray,
    rate: float,
    n_classes: int,
    previous: float | None = None,
    prior_alpha: float = MASS_PRIOR_ALPHA,
) -> float:
    """BACKGROUND destination mass w in MASS_BOUNDS maximising mass_objective via safeguarded analytic Newton on the
    strictly concave 1D objective. ``previous`` (clipped to MASS_BOUNDS) is returned when there is no information
    (n_classes < 1 or zero draws and stays) or if the search does not improve on it."""
    low, high = MASS_BOUNDS
    prev_clipped = None if previous is None else float(min(high, max(low, float(previous))))
    n_classes_i = int(n_classes)
    if n_classes_i < 1:
        return low if prev_clipped is None else prev_clipped
    sb = np.asarray(bg_stays, dtype=np.float64)
    sc = np.asarray(class_stays, dtype=np.float64)
    bg_d = max(0.0, float(bg_draws))
    cl_d = max(0.0, float(class_draws))
    if bg_d + cl_d <= 0.0 and (len(sb) == 0 or ordered_sum(sb) + ordered_sum(sc) <= 0.0):
        return low if prev_clipped is None else prev_clipped
    alpha = float(prior_alpha)
    a_d = bg_d + alpha
    b_d = cl_d + alpha
    rho = reset_probabilities(np.asarray(morgans, dtype=np.float64), float(rate))
    if len(rho) == 0:
        found = (
            float(min(high, max(low, a_d / (a_d + b_d))))
            if (a_d + b_d) > 0.0
            else (low if prev_clipped is None else prev_clipped)
        )
    else:
        inv_c = 1.0 / float(n_classes_i)
        rho_c = rho * inv_c
        one_m_rho = 1.0 - rho

        def derivs(w: float) -> tuple[float, float]:
            db = one_m_rho + rho * w
            dc = one_m_rho + rho_c * (1.0 - w)
            rb = rho / db
            rc = rho_c / dc
            g = a_d / w - b_d / (1.0 - w) + float(np.dot(sb, rb) - np.dot(sc, rc))
            h = -a_d / (w * w) - b_d / ((1.0 - w) * (1.0 - w)) - float(np.dot(sb, rb * rb) + np.dot(sc, rc * rc))
            return g, h

        if derivs(low)[0] <= 0.0:
            found = low
        elif derivs(high)[0] >= 0.0:
            found = high
        else:
            lo, hi = low, high
            w = float(min(hi, max(lo, a_d / (a_d + b_d)))) if (a_d + b_d) > 0.0 else math.sqrt(lo * hi)
            for _ in range(MASS_NEWTON_STEPS):
                g, h = derivs(w)
                if g > 0.0:
                    lo = w
                elif g < 0.0:
                    hi = w
                else:
                    break
                w_new = w - g / h if h < 0.0 else math.sqrt(lo * hi)
                if not (lo < w_new < hi):
                    w_new = math.sqrt(lo * hi)
                if abs(w_new - w) <= 1e-14 * w or (hi - lo) <= 1e-14 * w:
                    w = w_new
                    break
                w = w_new
            found = float(min(high, max(low, w)))
    if prev_clipped is not None:
        found_val = _mass_objective_rho(found, bg_d, cl_d, sb, sc, rho, n_classes_i, alpha)
        prev_val = _mass_objective_rho(prev_clipped, bg_d, cl_d, sb, sc, rho, n_classes_i, alpha)
        if found_val < prev_val:
            return prev_clipped
    return found


def rate_objective(
    rate: float, changes: np.ndarray, background_stays: np.ndarray, tracks: float, morgans: np.ndarray,
    destination: np.ndarray,
) -> float:
    """The reset rate's part of the expected complete-data log-likelihood, over the edges of positive map length:
    sum_e [m_e log rho_e + s_e log(1 - rho_e (1 - pi_B)) + (tracks - m_e - s_e) log(1 - rho_e (1 - pi_C))], with m_e
    the expected label changes, s_e the expected tracks staying on BACKGROUND, rho_e = 1 - exp(-r d_e), pi_B and pi_C
    the destination law of BACKGROUND and of a class (the moves' destination terms do not depend on r)."""
    positive = np.asarray(morgans, dtype=np.float64) > 0.0
    m = np.minimum(np.asarray(changes, dtype=np.float64)[positive], tracks)
    sb = np.clip(np.asarray(background_stays, dtype=np.float64)[positive], 0.0, tracks - m)
    sc = np.maximum(tracks - m - sb, 0.0)
    rho = reset_probabilities(np.asarray(morgans, dtype=np.float64)[positive], rate)
    destination = np.asarray(destination, dtype=np.float64)
    pb = float(destination[-1])
    pc = float(destination[0]) if len(destination) > 1 else pb
    return float(np.sum(m * np.log(rho) + sb * np.log1p(-rho * (1.0 - pb)) + sc * np.log1p(-rho * (1.0 - pc))))


def rate_update(
    changes: np.ndarray, background_stays: np.ndarray, tracks: float, morgans: np.ndarray, destination: np.ndarray,
    previous: float | None = None,
) -> float:
    """The reset rate r in RATE_BOUNDS maximising rate_objective: a 61-point log-spaced scan over pre-hoisted
    positive-length edge arrays followed by exact analytic-derivative brentq (with bounded Brent fallback) in log(r)
    across the top-2 local scan maxima. ``previous`` is kept when the search does not improve on it."""
    from scipy.optimize import brentq, minimize_scalar

    low, high = RATE_BOUNDS
    morg = np.asarray(morgans, dtype=np.float64)
    positive = morg > 0.0
    if tracks <= 0.0 or not np.any(positive) or len(destination) < 2:
        return low if previous is None else float(previous)  # no information on r
    d_pos = morg[positive]
    m = np.minimum(np.asarray(changes, dtype=np.float64)[positive], tracks)
    sb = np.clip(np.asarray(background_stays, dtype=np.float64)[positive], 0.0, tracks - m)
    sc = np.maximum(tracks - m - sb, 0.0)
    dest = np.asarray(destination, dtype=np.float64)
    q_b = 1.0 - float(dest[-1])
    q_c = 1.0 - float(dest[0])

    def objective(log_rate: float) -> float:
        rho = reset_probabilities(d_pos, math.exp(log_rate))
        return float(np.sum(m * np.log(rho) + sb * np.log1p(-rho * q_b) + sc * np.log1p(-rho * q_c)))

    def grad(log_rate: float) -> float:
        rd = math.exp(log_rate) * d_pos
        raw_rho = -np.expm1(-rd)
        unfloored = raw_rho > MINIMUM_SWITCH_PROBABILITY
        rho = np.where(unfloored, raw_rho, MINIMUM_SWITCH_PROBABILITY)
        drho = np.where(unfloored, rd * np.exp(-rd), 0.0)
        return float(np.sum((m / rho - sb * q_b / (1.0 - q_b * rho) - sc * q_c / (1.0 - q_c * rho)) * drho))

    if float(np.sum(m)) <= 0.0:
        # no expected move over edges of positive length: the objective falls with r, its maximum on RATE_BOUNDS is low
        if previous is not None and objective(math.log(low)) < objective(math.log(float(previous))):
            return float(previous)
        return low

    grid = np.linspace(math.log(low), math.log(high), RESET_RATE_SCAN_POINTS)
    values = [objective(float(x)) for x in grid]
    n_grid = len(grid)
    # Refine the top-2 local maxima on the log-rate scan (plus overall argmax) so a +-eps tie between
    # competing scan modes never switches the search bracket discontinuously (D08-27).
    local_max = [
        i for i in range(n_grid)
        if (i == 0 or values[i] >= values[i - 1]) and (i == n_grid - 1 or values[i] >= values[i + 1])
    ]
    best = int(np.argmax(values))
    if best not in local_max:
        local_max.append(best)
    local_max.sort(key=lambda idx: -values[idx])
    best_rate = low if best == 0 else (high if best == n_grid - 1 else float(math.exp(float(grid[best]))))
    best_val = values[best]
    seen_brackets: set[tuple[int, int]] = set()
    for peak in local_max[:2]:
        lo_i = max(0, peak - 1)
        hi_i = min(n_grid - 1, peak + 1)
        if (lo_i, hi_i) in seen_brackets:
            continue
        seen_brackets.add((lo_i, hi_i))
        lo, hi = float(grid[lo_i]), float(grid[hi_i])
        g_lo = grad(lo)
        g_hi = grad(hi)
        if g_lo > 0.0 and g_hi < 0.0:
            x_star = float(brentq(grad, lo, hi, xtol=1e-14, rtol=1e-14))
        else:
            res = minimize_scalar(lambda x: -objective(x), bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
            x_star = float(res.x)
        cand = float(min(high, max(low, math.exp(x_star))))
        cand_val = objective(math.log(cand))
        if cand_val > best_val:
            best_rate, best_val = cand, cand_val
    for boundary in (low, high):
        b_val = objective(math.log(boundary))
        if b_val > best_val:
            best_rate, best_val = boundary, b_val
    if previous is not None and best_val < objective(math.log(float(previous))):
        return float(previous)
    return best_rate


def fidelity_objective(share: float, rate: float, counts, edge_bp: np.ndarray) -> float:
    """The panel-error chain's part of the expected complete-data log-likelihood. ``counts`` = (s, kf, e, ke, ie, if_):
    per edge float64[E] the expected error-run starts s, kept faithful kf, run ends e and kept error ke of anchored
    labels that stay, and the expected anchored tracks drawn into error ie or faithful if_ fidelity from the
    stationary law (at the first bin and after a label move). With z_e = 1 - exp(-rate d_e) (d_e the edge's length
    in bp), a_e = share z_e and b_e = (1 - share) z_e:
        sum_e [s_e log a_e + kf_e log(1 - a_e) + e_e log b_e + ke_e log(1 - b_e)] + ie log share + if_ log(1 - share)."""
    s, kf, e, ke, ie, if_ = counts
    z = np.maximum(-np.expm1(-float(rate) * np.asarray(edge_bp, dtype=np.float64)), MINIMUM_SWITCH_PROBABILITY)
    a = share * z
    b = (1.0 - share) * z
    return float(
        np.sum(s * np.log(a) + kf * np.log1p(-a) + e * np.log(b) + ke * np.log1p(-b))
        + ie * math.log(share)
        + if_ * math.log1p(-share)
    )


def _fidelity_neg_value_and_grad(
    x: np.ndarray,
    counts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float],
    edge_bp: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Negative ``fidelity_objective`` and its exact analytic gradient in ``(log share, log rate)``."""
    s, kf, e, ke, ie, if_ = counts
    share = math.exp(float(x[0]))
    rate = math.exp(float(x[1]))
    rd = rate * edge_bp
    raw_z = -np.expm1(-rd)
    unfloored = raw_z > MINIMUM_SWITCH_PROBABILITY
    z = np.where(unfloored, raw_z, MINIMUM_SWITCH_PROBABILITY)
    a = share * z
    one_m_s = 1.0 - share
    b = one_m_s * z
    val = float(
        np.sum(s * np.log(a) + kf * np.log1p(-a) + e * np.log(b) + ke * np.log1p(-b))
        + ie * math.log(share)
        + if_ * math.log1p(-share)
    )
    s_over_1ms = share / one_m_s
    g_log_share = float(
        np.sum(s - kf * (a / (1.0 - a)) - e * s_over_1ms + ke * (a / (1.0 - b)))
        + ie
        - if_ * s_over_1ms
    )
    dz_dlogr = np.where(unfloored, rd * np.exp(-rd), 0.0)
    g_log_rate = float(
        np.sum(((s + e) / z - kf * (share / (1.0 - a)) - ke * (one_m_s / (1.0 - b))) * dz_dlogr)
    )
    return -val, np.array([-g_log_share, -g_log_rate], dtype=np.float64)


def _fidelity_val_grad_hess(
    u: float,
    v: float,
    counts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float],
    edge_bp: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    """Exact value, gradient, and 2x2 Hessian of ``fidelity_objective`` in ``(u, v) = (log share, log rate)``."""
    s, kf, e, ke, ie, if_ = counts
    share = math.exp(u)
    rate = math.exp(v)
    rd = rate * edge_bp
    raw_z = -np.expm1(-rd)
    unfloored = raw_z > MINIMUM_SWITCH_PROBABILITY
    z = np.where(unfloored, raw_z, MINIMUM_SWITCH_PROBABILITY)
    a = share * z
    one_m_s = 1.0 - share
    b = one_m_s * z
    one_m_a = 1.0 - a
    one_m_b = 1.0 - b
    val = float(
        np.sum(s * np.log(a) + kf * np.log1p(-a) + e * np.log(b) + ke * np.log1p(-b))
        + ie * u
        + if_ * math.log1p(-share)
    )
    s_over_1ms = share / one_m_s
    g_u = float(
        np.sum(s - kf * (a / one_m_a) - e * s_over_1ms + ke * (a / one_m_b))
        + ie
        - if_ * s_over_1ms
    )
    dz_dv = np.where(unfloored, rd * np.exp(-rd), 0.0)
    a_term = (s + e) / z - kf * (share / one_m_a) - ke * (one_m_s / one_m_b)
    g_v = float(np.sum(a_term * dz_dv))
    s_over_1ms2 = share / (one_m_s * one_m_s)
    inv_1ma2 = 1.0 / (one_m_a * one_m_a)
    inv_1mb2 = 1.0 / (one_m_b * one_m_b)
    h_uu = float(
        np.sum(-kf * a * inv_1ma2 - e * s_over_1ms2 + ke * a * (1.0 - z) * inv_1mb2)
        - if_ * s_over_1ms2
    )
    h_uv = float(np.sum((-kf * inv_1ma2 + ke * inv_1mb2) * share * dz_dv))
    da_dz = -(s + e) / (z * z) - kf * (share * share) * inv_1ma2 - ke * (one_m_s * one_m_s) * inv_1mb2
    h_vv = float(np.sum((da_dz * dz_dv + a_term * (1.0 - rd)) * dz_dv))
    return val, g_u, g_v, h_uu, h_uv, h_vv


def fidelity_update(counts, edge_bp: np.ndarray, previous: tuple[float, float]) -> tuple[float, float]:
    """(share, rate) in SHARE_BOUNDS x ERROR_RATE_BOUNDS maximising fidelity_objective: bounded quasi-Newton (L-BFGS-B)
    with exact analytic gradient in (log share, log rate) followed by safeguarded analytic 2x2 Newton polishing to
    machine-gradient accuracy, from the previous values, the unconditional tract-prior start, FIDELITY_RATE_STARTS
    log-spaced rates, and the regularized moment start; the previous values are kept unless the best start improves."""
    from scipy.optimize import minimize

    s = np.asarray(counts[0], dtype=np.float64)
    kf = np.asarray(counts[1], dtype=np.float64)
    e = np.asarray(counts[2], dtype=np.float64)
    ke = np.asarray(counts[3], dtype=np.float64)
    ie = float(counts[4])
    if_ = float(counts[5])
    counts_f64 = (s, kf, e, ke, ie, if_)
    edge_bp = np.asarray(edge_bp, dtype=np.float64)
    bounds = [
        (math.log(SHARE_BOUNDS[0]), math.log(SHARE_BOUNDS[1])),
        (math.log(ERROR_RATE_BOUNDS[0]), math.log(ERROR_RATE_BOUNDS[1])),
    ]

    def clip(value, low_high):
        return min(low_high[1], max(low_high[0], value))

    starts = [(clip(math.log(previous[0]), bounds[0]), clip(math.log(previous[1]), bounds[1]))]
    # Unconditional interior start at the shared tract prior avoids start-set discontinuities on flat/bimodal
    # surfaces (D08-27); deterministic rate starts across the bounds escape saturated-rate plateaus (Sol R3 #5).
    t_share, t_rate = tract_start()
    starts.append((clip(math.log(t_share), bounds[0]), clip(math.log(t_rate), bounds[1])))
    for log_rate in np.linspace(bounds[1][0], bounds[1][1], FIDELITY_RATE_STARTS):
        starts.append((clip(math.log(previous[0]), bounds[0]), float(log_rate)))
    # Unconditional regularized moment start (pseudocount floor prevents divide-by-zero without an on/off branch).
    error_bins = float(np.sum(s) + np.sum(ke))
    faithful_bins = float(np.sum(e) + np.sum(kf))
    error_bp = float(np.sum((s + ke) * edge_bp))
    exits = float(np.sum(e))
    share0 = (error_bins + 1e-12) / (error_bins + faithful_bins + 2e-12)
    share0 = float(min(SHARE_BOUNDS[1], max(SHARE_BOUNDS[0], share0)))
    rate0 = (exits + 1e-12) / (max(error_bp, 0.0) + 1e-12) / max(1.0 - share0, 1e-12)
    starts.append((clip(math.log(share0), bounds[0]), clip(math.log(max(rate0, ERROR_RATE_BOUNDS[0])), bounds[1])))
    best = (fidelity_objective(*previous, counts_f64, edge_bp), (previous[0], previous[1]))
    for x0 in starts:
        result = minimize(
            _fidelity_neg_value_and_grad,
            np.asarray(x0, dtype=np.float64),
            args=(counts_f64, edge_bp),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 0.0, "gtol": 1e-12},
        )
        candidate = (float(math.exp(result.x[0])), float(math.exp(result.x[1])))
        value = fidelity_objective(*candidate, counts_f64, edge_bp)
        if value > best[0]:
            best = (value, candidate)
    # Safeguarded 2x2 analytic Newton polish on the winning point: drives interior gradients to ~1e-13 where
    # function-value line searches stall at sqrt(eps_mach) ~ 1e-8 (essential once D08-11 removes log-grid rounding).
    u = clip(math.log(best[1][0]), bounds[0])
    v = clip(math.log(best[1][1]), bounds[1])
    for _ in range(8):
        val, g_u, g_v, h_uu, h_uv, h_vv = _fidelity_val_grad_hess(u, v, counts_f64, edge_bp)
        free_u = not ((u <= bounds[0][0] and g_u <= 0.0) or (u >= bounds[0][1] and g_u >= 0.0))
        free_v = not ((v <= bounds[1][0] and g_v <= 0.0) or (v >= bounds[1][1] and g_v >= 0.0))
        gnorm = max(abs(g_u) if free_u else 0.0, abs(g_v) if free_v else 0.0)
        if gnorm <= 1e-13:
            break
        du = 0.0
        dv = 0.0
        if free_u and free_v:
            det = h_uu * h_vv - h_uv * h_uv
            if h_uu < 0.0 and h_vv < 0.0 and det > 0.0:
                du = -(h_vv * g_u - h_uv * g_v) / det
                dv = -(-h_uv * g_u + h_uu * g_v) / det
            else:
                break
        elif free_u and h_uu < 0.0:
            du = -g_u / h_uu
        elif free_v and h_vv < 0.0:
            dv = -g_v / h_vv
        else:
            break
        if abs(du) <= 1e-14 and abs(dv) <= 1e-14:
            break
        step = 1.0
        accepted = False
        for _ in range(6):
            nu = clip(u + step * du, bounds[0])
            nv = clip(v + step * dv, bounds[1])
            nval, ng_u, ng_v, _, _, _ = _fidelity_val_grad_hess(nu, nv, counts_f64, edge_bp)
            n_free_u = not ((nu <= bounds[0][0] and ng_u <= 0.0) or (nu >= bounds[0][1] and ng_u >= 0.0))
            n_free_v = not ((nv <= bounds[1][0] and ng_v <= 0.0) or (nv >= bounds[1][1] and ng_v >= 0.0))
            ngnorm = max(abs(ng_u) if n_free_u else 0.0, abs(ng_v) if n_free_v else 0.0)
            if nval >= val - 1e-12 * max(1.0, abs(val)) and ngnorm < gnorm:
                u, v = nu, nv
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    polished = (float(math.exp(u)), float(math.exp(v)))
    polished_val = fidelity_objective(*polished, counts_f64, edge_bp)
    if polished_val >= best[0] - 1e-12 * max(1.0, abs(best[0])):
        return polished
    return best[1]


def model_for(
    morgans: np.ndarray, n_labels: int, rate: float, share: float, error_rate: float, site_correlation: float,
    trajectory=(), *, edge_bp: np.ndarray, mass: float,
) -> ChainModel:
    """The chain model at the given values; ``edge_bp`` float64[B - 1] the edges' lengths in bp (bin centres); ``mass``
    BACKGROUND's destination mass (per-component MAP-EM refined from the contig's unexplained-copy estimate, or
    supplied directly)."""
    return ChainModel(
        rate=float(rate),
        share=float(share),
        error_rate=float(error_rate),
        site_correlation=float(site_correlation),
        transition=track_transition(reset_probabilities(morgans, rate), destination_law(n_labels, mass)),
        fidelity=fidelity_table(edge_bp, share, error_rate),
        destination=destination_law(n_labels, mass),
        trajectory=tuple(trajectory),
    )


def tract_start() -> tuple[float, float]:
    """(share, rate per bp) of the run's shared tract process (science.shared.parameters): the panel-error chain's
    starting values (a run starts at share x rate and ends at (1 - share) x rate = 1 / TRACT_LENGTH_BP per bp)."""
    share = float(np.clip(TRACT_SHARE, *SHARE_BOUNDS))
    return share, float(np.clip(1.0 / (TRACT_LENGTH_BP * (1.0 - share)), *ERROR_RATE_BOUNDS))


def check_em_log_likelihoods(log_likelihoods, *, site_correlation: float = math.nan, first_update: int = 0) -> None:
    """Fail fast on a corrupted copying-model EM (AGENTS 5.3): raise InvariantError when an EM objective
    (log-likelihood or MAP objective) of the sequence (the k-th after ``first_update`` + k updates) is not finite, or
    is below its predecessor by more than EM_DECREASE_RELATIVE x |objective| + EM_DECREASE_NATS. estimate_chain's
    updates never lower it beyond rounding (parameters.EM_DECREASE_RELATIVE)."""
    values = [float(value) for value in log_likelihoods]
    for k, current in enumerate(values):
        updates = first_update + k
        if not math.isfinite(current):
            raise InvariantError(
                f"copying-model EM (site correlation {site_correlation:g}): the EM objective (log-likelihood or MAP "
                f"objective) after {updates} updates is {current}"
            )
        if k:
            previous = values[k - 1]
            tolerance = EM_DECREASE_RELATIVE * max(abs(previous), abs(current)) + EM_DECREASE_NATS
            if previous - current > tolerance:
                raise InvariantError(
                    f"copying-model EM (site correlation {site_correlation:g}): update {updates} lowered the "
                    f"EM objective (log-likelihood or MAP objective) by {previous - current:.6g} nats "
                    f"({previous:.12g} -> {current:.12g}; tolerance {tolerance:.3g}), so its E-step is numerically "
                    f"corrupted; the fit is not returned"
                )


def _batch_chain_statistics(
    raw, tracks: TrackStates, capable: np.ndarray, transition: np.ndarray, fidelity_edges: np.ndarray,
    share: float, eligible: np.ndarray, destination: np.ndarray, *, bin_likelihood: bool = False, stays: bool = False,
):
    """Dispatch ``chain_statistics`` to ``read_decode`` for read-state batches, else scalar ``fidelity``."""
    if isinstance(raw, fidelity_blocks.PackedBatch):
        raw = raw.ordered()
    if hasattr(raw, "path_only"):
        from .read_decode import chain_statistics as read_chain_statistics

        return read_chain_statistics(
            raw, tracks, capable, transition, fidelity_edges, share, eligible, destination,
            bin_likelihood=bin_likelihood, stays=stays,
        )
    return chain_statistics(
        raw, tracks, capable, transition, fidelity_edges, share, eligible, destination,
        bin_likelihood=bin_likelihood, stays=stays,
    )


def _em_step(
    rate: float,
    share: float,
    error_rate: float,
    mass: float,
    raw_batches,
    tracks_states: TrackStates,
    capable: np.ndarray,
    morgans: np.ndarray,
    edge_bp: np.ndarray,
    *,
    estimate_mass: bool,
    on_objective=None,
    amplitudes: fidelity_blocks.Amplitudes | None = None,
) -> tuple[float, float, float, float, float, int]:
    """One exact MAP-EM fixed-point update (E-step across ``raw_batches()`` + coordinate-ascent M-step).

    Returns ``(next_rate, next_share, next_error_rate, next_mass, map_objective, total_tracks)``, where
    ``map_objective`` is evaluated at the input parameters ``(rate, share, error_rate, mass)``. If ``on_objective`` is
    supplied it is invoked on ``map_objective`` before the M-step so corrupted E-steps fail fast.
    """
    n_labels = len(capable)
    n_classes = n_labels - 1
    destination = destination_law(n_labels, mass)
    transition = track_transition(reset_probabilities(morgans, rate), destination)
    fidelity_edges = fidelity_table(edge_bp, share, error_rate)
    sample_statistics = []
    tracks = 0
    if amplitudes is not None and not fidelity_blocks.safe_geometry(transition, fidelity_edges, share, destination):
        amplitudes = None
    for index, (raw, eligible) in enumerate(raw_batches()):
        event_counts = None
        if amplitudes is not None:
            event_counts = amplitudes.statistics(index, raw, transition, fidelity_edges, share, eligible, destination)
        if event_counts is None:
            stats = _batch_chain_statistics(
                raw, tracks_states, capable, transition, fidelity_edges, share, eligible, destination, stays=True,
            )
            event_counts = stats[:10] + (stats[11], stats[12])
        sample_statistics.append(event_counts)
        tracks += 2 * int(np.count_nonzero(eligible))
    if tracks == 0:
        return rate, share, error_rate, mass, math.nan, 0
    # Concatenate contiguous sample batches, then parallel Numba ordered_sum(axis=0) per edge (A35-09).
    # Stationary draws are ONE 2N-term sum, never two separately rounded sums.
    c, s, e, kf, ke, into_error, into_faithful, first_error, first_faithful, ll, bg, bg_bins = (
        np.concatenate([batch[index] for batch in sample_statistics], axis=0) for index in range(12)
    )
    if len(morgans):
        changes, background_stays, s_edges, kf_edges, e_edges, ke_edges = (
            ordered_sum(arr, axis=0) for arr in (c, bg, s, kf, e, ke)
        )
    else:
        empty_e = np.zeros(0, dtype=np.float64)
        changes = background_stays = s_edges = kf_edges = e_edges = ke_edges = empty_e
    bg_marginal = ordered_sum(bg_bins, axis=0) if bg_bins.shape[1] else np.zeros(0, dtype=np.float64)
    counts = (
        s_edges, kf_edges, e_edges, ke_edges,
        ordered_sum(np.concatenate((into_error, first_error))),
        ordered_sum(np.concatenate((into_faithful, first_faithful))),
    )
    map_objective = ordered_sum(ll) + (_mass_log_prior(mass, n_classes) if estimate_mass else 0.0)
    if on_objective is not None:
        on_objective(map_objective)
    total_tracks = float(tracks)
    next_rate = rate_update(changes, background_stays, total_tracks, morgans, destination, previous=rate)
    next_share, next_error_rate = (
        fidelity_update(counts, edge_bp, (share, error_rate)) if np.any(capable) else (share, error_rate)
    )
    next_mass = mass
    if estimate_mass and n_classes >= 1 and len(bg_marginal) >= 1:
        total_draws = total_tracks + ordered_sum(changes)
        bg_draws = min(total_draws, max(0.0, ordered_sum(bg_marginal) - ordered_sum(background_stays)))
        class_draws = max(0.0, total_draws - bg_draws)
        class_stays = np.maximum(0.0, total_tracks - changes - background_stays)
        next_mass = mass_update(
            bg_draws, class_draws, background_stays, class_stays, morgans, next_rate, n_classes,
            previous=mass, prior_alpha=MASS_PRIOR_ALPHA,
        )
    return next_rate, next_share, next_error_rate, next_mass, map_objective, tracks


def estimate_chain(
    raw_batches, capable: np.ndarray, morgans: np.ndarray, config, *, site_correlation: float, final_likelihood: bool = False,
    edge_bp: np.ndarray, mass: float, estimate_mass: bool = True,
    amplitude_cache_bytes: int | None = None,
) -> ChainModel:
    """MAP-EM estimate of (r, share, rate, mass) over all eligible samples of a component, with BACKGROUND's
    destination mass ``w`` initialised from ``mass`` (the contig's discovery estimate of the unexplained copy's mass,
    contracts.discovery.UnexplainedCopyEstimate) and refined at painting's bin scale via ``mass_update`` under a
    Beta(1 + alpha, 1 + alpha) = Beta(3/2, 3/2) log-prior (half-draw Jeffreys/Krichevsky-Trofimov pseudocount
    alpha = 0.5, whose MAP mode matches the Beta(1/2, 1/2) posterior mean (x + 1/2) / (n + 1)) on stationary draws
    (or held fixed when ``estimate_mass=False``). ``raw_batches()``
    yields (tempered label emissions float64[n, S*S, B] or PackedBatch, eligible bool[n]) for every sample.
    It is called once per update. A non-None amplitude budget enables the symmetric
    scalar E-step on fixed, identically ordered batches. Zero retains no
    batches between steps. Larger histories use the ordinary checkpointed chain.

    From the fixed starting values (PaintingParameters.initial_* and clipped ``mass``), ``estimation_iterations``
    updates run, each an exact forward-backward pass under the current values (chain_statistics) followed by coordinate
    ascent on the expected complete-data MAP objective: r by rate_update, (share, rate) by fidelity_update, and w by
    mass_update (using the mirror-symmetric total expected BACKGROUND stationary draws sum_b b_b - sum_e s_{B,e});
    no update lowers its part of the objective. A fixed number of updates from fixed starts: a deterministic, truncated
    estimator, not a convergence test. The results are clipped to their bounds and rounded to ``estimate_grid`` in
    natural-log space. The trajectory records, per update, the new (r, share, error_rate) and the exact MAP objective
    (the tempered log-likelihood plus the Beta(1 + alpha, 1 + alpha) = Beta(3/2, 3/2) log-prior on w when
    ``estimate_mass`` is enabled, the first bin's label prior included) under the values before that update. The
    monotonicity guard checks that objective via check_em_log_likelihoods and raises InvariantError if it is not finite
    or falls beyond rounding.
    """
    capable = np.ascontiguousarray(capable, dtype=np.int64)
    n_labels = len(capable)
    n_classes = n_labels - 1
    tracks_states = track_states(capable)
    amplitudes = None
    if amplitude_cache_bytes is not None and n_classes > 0 and np.all(capable[:-1]) and not capable[-1]:
        amplitudes = fidelity_blocks.Amplitudes(amplitude_cache_bytes)
    rate = float(np.clip(config.initial_switch_rate, *RATE_BOUNDS))
    edge_bp = np.ascontiguousarray(edge_bp, dtype=np.float64)
    share, error_rate = tract_start() if np.any(capable) else (SHARE_BOUNDS[0], ERROR_RATE_BOUNDS[1])
    site_correlation = float(site_correlation)
    estimate_mass = bool(estimate_mass)
    mass = float(np.clip(mass, *MASS_BOUNDS)) if (estimate_mass and n_classes >= 1) else float(mass)
    trajectory = []
    def _check_obj(obj: float) -> None:
        check_em_log_likelihoods(
            (trajectory[-1][3], obj) if trajectory else (obj,),
            site_correlation=site_correlation, first_update=max(0, len(trajectory) - 1),
        )

    for _ in range(int(config.estimation_iterations)):
        next_rate, next_share, next_error_rate, next_mass, map_objective, tracks = _em_step(
            rate, share, error_rate, mass, raw_batches, tracks_states, capable, morgans, edge_bp,
            estimate_mass=estimate_mass, on_objective=_check_obj, amplitudes=amplitudes,
        )
        if tracks == 0:
            break
        rate, share, error_rate, mass = next_rate, next_share, next_error_rate, next_mass
        trajectory.append((rate, share, error_rate, map_objective))
    del amplitudes
    # Keep continuous clipped float64 MAP/MLE parameters without log-grid quantization (D08-11).
    model = model_for(
        morgans,
        n_labels,
        float(min(RATE_BOUNDS[1], max(RATE_BOUNDS[0], rate))),
        float(min(SHARE_BOUNDS[1], max(SHARE_BOUNDS[0], share))),
        float(min(ERROR_RATE_BOUNDS[1], max(ERROR_RATE_BOUNDS[0], error_rate))),
        site_correlation,
        trajectory,
        edge_bp=edge_bp,
        mass=float(min(MASS_BOUNDS[1], max(MASS_BOUNDS[0], mass))) if (estimate_mass and n_classes >= 1) else float(mass),
    )
    if not final_likelihood:
        return model
    # One more exact forward-backward pass at the returned values (the calibration's support curve, ADVICE2 14.1(6)).
    parts, regime, bins = [], [], []
    transition = model.transition.copy()
    fidelity_edges = model.fidelity.copy()
    for raw, eligible in raw_batches():
        statistics = _batch_chain_statistics(
            raw, tracks_states, capable, transition, fidelity_edges, model.share, eligible, model.destination,
            bin_likelihood=True,
        )
        parts.append(statistics[9])
        bins.append(statistics[11])
        c, starts, ends, kept_faithful, kept_error, into_error, into_faithful, first_error, first_faithful = statistics[:9]
        faithful_bins = kept_faithful.sum(axis=1) + ends.sum(axis=1) + into_faithful + first_faithful
        error_bins = kept_error.sum(axis=1) + starts.sum(axis=1) + into_error + first_error
        regime.append(np.stack((c.sum(axis=1), faithful_bins, error_bins), axis=1))
    per_sample = np.concatenate(parts).astype(np.float64) if parts else np.zeros(0)
    fitted = ordered_sum(per_sample) if parts else 0.0
    rows = np.concatenate(regime, axis=0) if regime else np.zeros((0, 3))
    counts = tuple(float(ordered_sum(np.ascontiguousarray(rows[:, k]))) for k in range(3)) if parts else (0.0, 0.0, 0.0)
    per_bin = (
        ordered_sum(np.concatenate(bins, axis=0), axis=0) if bins else np.zeros(len(morgans) + 1)
    ).astype(np.float64)
    return replace(
        model, fitted_log_likelihood=float(fitted), fitted_sample_log_likelihood=per_sample, fitted_counts=counts,
        fitted_bin_log_likelihood=per_bin,
    )

# ------------------------------------------------------------------------------------------------------- decoding


def label_paths(
    raw: np.ndarray,
    model: ChainModel,
    capable: np.ndarray,
    *,
    reverse: bool,
    tie: float = VITERBI_TIE,
    checkpoint_stride: int | None = None,
) -> np.ndarray:
    """int32[N, 2, B] Viterbi labels of the (tempered) label emissions ``raw`` [N, S*S, B] under ``model``. The mirrored
    convention expands the reversed label emissions directly, so one expanded table (8 S'^2 B bytes per sample) is
    alive at a time (viterbi_track_states would copy the expanded table)."""
    if hasattr(raw, "path_only"):
        # a read-state batch reaching label continuity's painted-switch comparison: label continuity compares
        # relabellings on the emissions without read state throughout (its part emissions are built without it), so
        # its check uses the batch's scalar part too; the painting's own decode goes through painting.read_decode
        raw = raw.raw
    tracks = track_states(capable)
    capable = np.require(capable, dtype=np.int64, requirements=("C", "W"))
    n_pairs = tracks.n_track * tracks.n_track
    if n_pairs > 65535:
        raise ValueError(f"label_paths uint16 backpointers support <= 65535 track pairs; got {n_pairs}")
    stride = (
        viterbi_checkpoint_stride(raw.shape[2], n_pairs)
        if checkpoint_stride is None
        else max(1, int(checkpoint_stride))
    )
    if not reverse:
        states = viterbi_track_states(
            raw, tracks, capable, model.transition, model.fidelity, model.share,
            model.destination, tie=tie, checkpoint_stride=stride,
        )
    else:
        states = _viterbi_kernel(
            np.require(raw, dtype=np.float64, requirements=("C", "W")),
            tracks.labels,
            tracks.fidelity,
            tracks.error_of,
            capable,
            initial_log(tracks, capable, model.share, model.destination),
            np.require(model.transition[::-1], dtype=np.float64, requirements=("C", "W")),
            np.require(model.fidelity[::-1], dtype=np.float64, requirements=("C", "W")),
            float(model.share),
            float(tie),
            True,
            True,
            np.int64(stride),
        )
    # Map the mirrored chain's states to labels in the original bin order inside one kernel.
    return _track_labels(states, np.ascontiguousarray(tracks.labels, dtype=np.int64), bool(reverse))


def painted_switches(
    raw: np.ndarray, model: ChainModel, capable: np.ndarray, eligible: np.ndarray, *, tie: float = VITERBI_TIE
) -> np.ndarray:
    """int64[N] painted switches exactly as the painting reports them: the minimum unordered label changes of the two
    traceback conventions' Viterbi paths, the fewer of the two (0 for ineligible samples)."""
    switches = np.minimum(
        hmm.minimum_switch_counts(label_paths(raw, model, capable, reverse=False, tie=tie)),
        hmm.minimum_switch_counts(label_paths(raw, model, capable, reverse=True, tie=tie)),
    )
    switches[~np.asarray(eligible, dtype=np.bool_)] = 0
    return switches


def _finish_decode_candidates(
    primary_labels: np.ndarray,
    secondary_labels: np.ndarray,
    local_keys,
    named_alleles,
    observed,
    bin_starts,
    bin_stops,
    n_classes,
    distinct_bg=None,
):
    """Turn primary and mirrored Viterbi label paths into canonical-order paths, combined masks and switch counts."""
    decoded = []
    for raw_labels in (primary_labels, secondary_labels):
        paths = hmm.parsimonious_track_order(raw_labels, local_keys, n_classes)
        masks = hmm.switch_interval_masks(paths, named_alleles, observed, bin_starts, bin_stops, n_classes, distinct_bg)
        decoded.append((paths, masks))
    (paths, primary), (other_paths, secondary) = decoded
    counts = np.minimum(hmm.minimum_switch_counts(paths), hmm.minimum_switch_counts(other_paths))
    masks = hmm.combine_candidate_masks(primary, secondary)
    hmm.apply_track_order(hmm.canonical_track_order(masks, local_keys, n_classes), paths, masks)
    return paths, masks, counts, other_paths


def decode_candidates(
    raw,
    model: ChainModel,
    capable,
    local_keys,
    named_alleles,
    observed,
    bin_starts,
    bin_stops,
    n_classes,
    *,
    reverse: bool,
    tie: float = VITERBI_TIE,
    distinct_bg=None,
):
    """(paths int32[N, 2, B], candidate masks int64[N, 2, B], switch counts int64[N], the mirrored convention's
    paths int32[N, 2, B]) of one batch: painting.fidelity.decode_candidates for the chain's Viterbi labels (the run's
    convention, with the mirrored one; switch intervals, combined masks and the canonical track order as there)."""
    return _finish_decode_candidates(
        label_paths(raw, model, capable, reverse=bool(reverse), tie=tie),
        label_paths(raw, model, capable, reverse=not bool(reverse), tie=tie),
        local_keys, named_alleles, observed, bin_starts, bin_stops, n_classes, distinct_bg,
    )


def _posteriors_from_masses(
    masses: np.ndarray, n_labels: int, paths, other_paths, public_ids, local_keys, *,
    errors: bool = False, genotypes=None, pairs: int = 0,
):
    """Compute (qf, qaf[, u, v][, top_states, top_masses][, dosage_laws]) from slice-major 4D posterior masses."""
    faithful = masses[0]
    qf, qaf = masses_from_pairs(
        faithful,
        np.left_shift(np.int64(1), paths.astype(np.int64)),
        np.left_shift(np.int64(1), other_paths.astype(np.int64)),
        np.ascontiguousarray(public_ids),
        np.ascontiguousarray(local_keys),
    )
    out = (qf, qaf)
    if errors:
        out += label_errors(
            masses[1], np.ascontiguousarray(paths, dtype=np.int32), np.ascontiguousarray(local_keys, dtype=np.int32),
        )
    if pairs:
        out += top_pair_masses(faithful, n_labels, int(pairs))
    del faithful
    if genotypes is not None:
        from .genotype_laws import dosage_laws

        out += (dosage_laws(masses[1 + int(errors)], *genotypes),)
    return out


def release_posteriors(
    raw, model: ChainModel, capable, paths, other_paths, public_ids, local_keys, *, errors: bool = False, genotypes=None,
    pairs: int = 0,
):
    """qF and qAF float64[N,B], the smaller faithful Viterbi-pair mass over both conventions; with ``errors`` also the
    label-error statistic (u [N, B], v [N, 2, B]) of the released convention's labels ``paths`` (label_errors), from
    the same forward-backward pass; with ``pairs`` > 0 also the ``pairs`` largest faithful unordered pair masses
    (top_pair_masses: states, masses), before the genotype laws."""
    tracks = track_states(capable)
    *_, masses = chain_statistics(
        raw, tracks, capable, model.transition, model.fidelity, model.share,
        np.ones(raw.shape[0], dtype=np.bool_), model.destination, want_masses=True,
        label_masses=bool(errors), emission_masses=genotypes is not None, need_stats=False, slice_major=True,
    )
    return _posteriors_from_masses(
        masses, len(capable), paths, other_paths, public_ids, local_keys,
        errors=bool(errors), genotypes=genotypes, pairs=int(pairs),
    )
