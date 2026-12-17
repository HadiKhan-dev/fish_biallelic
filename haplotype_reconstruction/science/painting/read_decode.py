"""Read-state counterparts of painting.fidelity's batch wrappers (PaintingParameters.read_classes > 1).

A batch's emissions with the read state carried (ReadEmissions): the tempered label emissions of the model without
read state plus, per sample, unordered label pair and bin, the read matrix of tempered per-configuration ratios and
its log scale (painting.read_operator), and the class law at the component's first selected site. Each wrapper mirrors
fidelity's (chain_statistics, label_paths, decode_candidates, release_posteriors) through painting.read_chain's
kernels and shares fidelity's candidate/posterior finalisers; painting.fidelity and painting.run dispatch a batch here
when it carries the read state (``hasattr(raw, "path_only")``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel
from .fidelity import (
    VITERBI_TIE,
    ChainModel,
    _finish_decode_candidates,
    _posteriors_from_masses,
    _track_labels,
    initial_log,
    track_states,
)
from .hmm_core import slice_chain_outputs
from .read_chain import read_chain_kernel, read_viterbi_kernel, track_pair_maps
from .read_factor import full_swap_classes

__all__ = ["ReadEmissions", "chain_statistics", "label_paths", "decode_candidates", "release_posteriors"]

# Elements per work item of the parallel copy into the fit buffer (dimension-only scheduling: no effect on any value).
COPY_BLOCK = 1 << 16


@kernel(overloads=("f32[1]:?, f32[1]", "f64[1]:?, f64[1]"), cache=True, parallel=True, nogil=True)
def _copy_blocks(source, target):
    """target[:] = source[:] in parallel over blocks of COPY_BLOCK elements."""
    for block in prange((len(source) + COPY_BLOCK - 1) // COPY_BLOCK):
        for k in range(block * COPY_BLOCK, min(len(source), (block + 1) * COPY_BLOCK)):
            target[k] = source[k]


def _copy_into(target: np.ndarray, source: np.ndarray) -> None:
    """target[...] = source: C-contiguous float32 or float64 arrays of one shape and dtype are copied in parallel on the
    calling thread's Numba team (_copy_blocks), anything else by NumPy assignment (the same values)."""
    if (target.shape == source.shape and target.dtype == source.dtype and target.dtype in (np.float32, np.float64)
            and target.flags.c_contiguous and source.flags.c_contiguous and target.flags.writeable):
        flat = source.reshape(-1)
        with bounded_team(-(-len(flat) // COPY_BLOCK)):
            _copy_blocks(flat, target.reshape(-1))
    else:
        target[...] = source


def _copy_optional_slice(buf: np.ndarray | None, src: np.ndarray | None, rows: slice, *, dtype, default=None):
    """Copy an optional per-sample array slice into ``buf[rows]`` (or return a standalone copy when ``buf`` is None)."""
    if buf is not None:
        view = buf[rows]
        if src is None:
            view[:] = default
        else:
            _copy_into(view, src)
        return view
    return None if src is None else np.array(src, dtype=dtype, copy=True)


@dataclass(frozen=True)
class ReadEmissions:
    """One sample batch's emissions with the read state (an in-memory batch, never stored)."""

    raw: np.ndarray          # float64[N, S*S, B] tempered label emissions (the model without read state)
    read: np.ndarray         # float32[N, U, B, C, C] read matrices per unordered label pair (triu order)
    read_log: np.ndarray     # float64[N, U, B] their log scales
    initial: np.ndarray      # float64[N, C] class law at the component's first selected site
    minor: int               # split-class parameter (C = 2 minor + 3 own classes, and the foreign class when carried)
    confidence: Callable[[], tuple] | None = None
    label: Callable[[], tuple] | None = None
    bypass: np.ndarray | None = None  # bool[N], rows supported on class zero alone by design
    # Exact scalar rescaling ratios D_eff(path) / D_eff(target) float64[N, B] for at_confidence / at_label (M-B17).
    confidence_ratio: np.ndarray | None = None
    label_ratio: np.ndarray | None = None

    def with_raw(self, scaled_raw: np.ndarray) -> ReadEmissions:
        """Replace only the scalar label emissions."""
        return replace(self, raw=scaled_raw)

    def _at_strength(self, scaled_raw, ratio, build):
        exact_raw = self.raw * ratio[:, None, :] if (ratio is not None and self.raw.size) else scaled_raw
        if build is None:
            return replace(self.path_only(), raw=exact_raw, confidence_ratio=None, label_ratio=None)
        read, read_log = build()
        # A36-01: immediately release deferred site_tape & intermediates (8.6-11.7 GiB/contig) after materialising.
        for attr in ("tape", "initial", "weight", "shared", "matrices", "scales"):
            if hasattr(build, attr):
                setattr(build, attr, None)
        return ReadEmissions(exact_raw, read, read_log, self.initial, self.minor, bypass=self.bypass)

    def at_confidence(self, scaled_raw):
        return self._at_strength(scaled_raw, self.confidence_ratio, self.confidence)

    def at_label(self, scaled_raw):
        return self._at_strength(scaled_raw, self.label_ratio, self.label)

    def path_only(self):
        """Drop deferred strengths when holding the batch for repeated copying fits."""
        return replace(self, confidence=None, label=None)

    @property
    def matrix_width(self):
        return self.read.shape[-1]

    @property
    def shape(self):
        return self.raw.shape

    def fit_buffer(self, samples):
        """Allocate one contiguous fit input; builder batches will fill its sample slices."""
        raw, read, read_log, initial = (
            np.empty((samples, *array.shape[1:]), array.dtype)
            for array in (self.raw, self.read, self.read_log, self.initial)
        )
        # A22-B6: always allocate bypass buffer so mixed None / non-None batches never drop or corrupt bypass flags.
        bypass = np.zeros(samples, dtype=np.bool_)
        conf_ratio, label_ratio = (
            None if arr is None else np.empty((samples, *arr.shape[1:]), dtype=np.float64)
            for arr in (self.confidence_ratio, self.label_ratio)
        )
        return ReadEmissions(
            raw, read, read_log, initial, self.minor, bypass=bypass,
            confidence_ratio=conf_ratio, label_ratio=label_ratio,
        )

    def copy_fit_slice(self, batch, start, stop):
        """Fill a range of the fit buffer and return its view."""
        rows = slice(start, stop)
        raw, read, log, initial = self.raw[rows], self.read[rows], self.read_log[rows], self.initial[rows]
        for target, source in ((raw, batch.raw), (read, batch.read), (log, batch.read_log), (initial, batch.initial)):
            _copy_into(target, source)
        bypass = _copy_optional_slice(self.bypass, batch.bypass, rows, dtype=np.bool_, default=False)
        conf_ratio = _copy_optional_slice(
            self.confidence_ratio if batch.confidence_ratio is not None else None,
            batch.confidence_ratio, rows, dtype=np.float64,
        )
        label_ratio = _copy_optional_slice(
            self.label_ratio if batch.label_ratio is not None else None,
            batch.label_ratio, rows, dtype=np.float64,
        )
        return ReadEmissions(
            raw, read, log, initial, self.minor, bypass=bypass,
            confidence_ratio=conf_ratio, label_ratio=label_ratio,
        )

    def chain_inputs(self):
        """(read matrices, log scales, entry class law, the class permutation exchanging the homologues): the foreign
        class, when carried, is the last class and is its own image."""
        return (
            np.require(self.read, dtype=np.float32, requirements=("C", "W")),
            np.require(self.read_log, dtype=np.float64, requirements=("C", "W")),
            np.require(self.initial, dtype=np.float64, requirements=("C", "W")),
            full_swap_classes(self.minor, self.initial.shape[1]),
        )


def _maps(tracks, n_labels):
    return track_pair_maps(tracks.labels, tracks.emission, n_labels)


def chain_statistics(emissions: ReadEmissions, tracks, capable, transition, fidelity_edges, share, eligible,
                     destination, *, want_masses=False, emission_masses=False, label_masses=False,
                     bin_likelihood=False, need_stats=True, stays=False, slice_major=False):
    """fidelity.chain_statistics with the read classes carried (same outputs); ``transition`` float64[B - 1, 2, S]."""
    capable = np.require(capable, dtype=np.int64, requirements=("C", "W"))
    unordered, swap = _maps(tracks, len(capable))
    read, logs, entry, perm = emissions.chain_inputs()
    result = read_chain_kernel(
        np.require(emissions.raw, dtype=np.float64, requirements=("C", "W")),
        read, logs, unordered, swap, perm, entry,
        tracks.labels, tracks.fidelity, tracks.error_of, capable, initial_log(tracks, capable, share, destination),
        np.require(transition, dtype=np.float64, requirements=("C", "W")),
        np.require(fidelity_edges, dtype=np.float64, requirements=("C", "W")), float(share),
        np.require(eligible, dtype=np.bool_, requirements=("C", "W")), bool(want_masses), bool(emission_masses),
        bool(label_masses), bool(bin_likelihood), need_stats=bool(need_stats), slice_major=bool(slice_major),
    )
    return slice_chain_outputs(result, result[10], bin_likelihood=bool(bin_likelihood), stays=bool(stays))


def label_paths(emissions: ReadEmissions, model: ChainModel, capable, *, reverse: bool, tie: float = VITERBI_TIE):
    return _label_paths(emissions, model, capable, reverse, tie, both=False)


def _label_paths(emissions, model, capable, reverse, tie, *, both):
    """Decode with the retained-history path search and the read state summed along each retained path."""
    tracks = track_states(capable)
    capable = np.require(capable, dtype=np.int64, requirements=("C", "W"))
    unordered, swap = _maps(tracks, len(capable))
    # The read matrices and raw emissions stay in their own bin order (the kernel reads the mirrored bin).
    read, logs, entry, perm = emissions.chain_inputs()
    states = read_viterbi_kernel(
        np.require(emissions.raw, dtype=np.float64, requirements=("C", "W")), read, logs,
        unordered, swap, perm, entry, tracks.labels, tracks.fidelity,
        tracks.error_of, capable, initial_log(tracks, capable, model.share, model.destination),
        np.require(model.transition, dtype=np.float64, requirements=("C", "W")),
        np.require(model.fidelity, dtype=np.float64, requirements=("C", "W")), float(model.share), float(tie),
        bool(reverse), both=both, bypass=emissions.bypass, original_order=True,
    )
    labels = np.ascontiguousarray(tracks.labels, dtype=np.int64)
    if both:
        return (_track_labels(states[0], labels, False), _track_labels(states[1], labels, True))
    return _track_labels(states, labels, bool(reverse))


def decode_candidates(emissions: ReadEmissions, model, capable, local_keys, named_alleles, observed, bin_starts,
                      bin_stops, n_classes, *, reverse: bool, tie: float = VITERBI_TIE, distinct_bg=None):
    """fidelity.decode_candidates through the read-state Viterbi of both conventions."""
    paths_by_direction = _label_paths(emissions, model, capable, reverse, tie, both=True)
    return _finish_decode_candidates(
        paths_by_direction[bool(reverse)], paths_by_direction[not bool(reverse)],
        local_keys, named_alleles, observed, bin_starts, bin_stops, n_classes, distinct_bg,
    )


def release_posteriors(emissions: ReadEmissions, model, capable, paths, other_paths, public_ids, local_keys, *,
                       errors: bool = False, genotypes=None, pairs: int = 0):
    """fidelity.release_posteriors from the read-state forward-backward."""
    tracks = track_states(capable)
    *_, masses = chain_statistics(
        emissions, tracks, capable, model.transition, model.fidelity, model.share,
        np.ones(emissions.raw.shape[0], dtype=np.bool_), model.destination, want_masses=True,
        label_masses=bool(errors), emission_masses=genotypes is not None, need_stats=False, slice_major=True,
    )
    return _posteriors_from_masses(
        masses, len(capable), paths, other_paths, public_ids, local_keys,
        errors=bool(errors), genotypes=genotypes, pairs=int(pairs),
    )
