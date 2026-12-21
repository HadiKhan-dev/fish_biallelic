"""Windowed evidence reading, emission gathering, batch thread-claiming and ephemeral contig progress.

Kept separate from stages.painting.tasks and stages.painting.compute so calibration_tasks can read evidence
windows and gather tempered emissions without pulling painting's compute/read_state graph into calibration's
code-dependency closure (A23-S3).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ...contracts.likelihoods import LikelihoodView
from ...contracts.observations import gather_observed
from ...contracts.roles import require_schema
from ...core.errors import InvariantError
from ...science.painting.emissions import (
    ArraySource,
    contig_columns,
    gather_sites,
    mix_window,
    tempered_into,
    window_bin_starts,
)
from ...science.painting.parameters import WINDOW_BYTES, PaintingParameters
from ...science.shared.cohort import gather_laws
from ...science.shared.observation import background_likelihoods, coded_source
from ...store.codec import FAST_CLEVEL
from ...store.container import CheckpointFile
from ...store.protocol import publish, read_items, resume
from ...store.slices import WindowArray
from ..evidence.records import SCHEMA as EVIDENCE_SCHEMA
from ..evidence.records import open_arrays as evidence_windows

__all__ = ["WindowEvidence", "read_evidence", "windowed_emissions", "_at_batch_boundary", "_Progress"]


@dataclass(frozen=True)
class WindowEvidence:
    """Borrowed all-sample sources valid only inside read_evidence's context."""

    contig: str
    sample_ids: tuple[str, ...]
    likelihoods: ArraySource
    observed: ArraySource
    payload_identity: str
    loo_frequencies: np.ndarray
    positions: np.ndarray | None = None
    search_alleles_reversed: bool = False


@contextmanager
def read_evidence(file: CheckpointFile, expected: str, *, coordinates: bool = False) -> Iterator[WindowEvidence]:
    """Verify identity before opening checked evidence windows; never mask founder QC."""
    items = ("schema", "contig", "sample_ids", "payload_identity", "loo_frequencies")
    if coordinates:
        items += ("positions", "search_alleles_reversed")
    found = read_items(file, "evidence", expected, items)
    if found is None:
        raise InvariantError("painting requires the evidence record")
    payload = found.payload
    require_schema(payload, EVIDENCE_SCHEMA)
    with evidence_windows(file, ("likelihoods", "observed"), expected_identity=expected) as arrays:
        if arrays is None:
            raise InvariantError("evidence disappeared before painting windows opened")
        yield WindowEvidence(
            payload["contig"],
            tuple(payload["sample_ids"]),
            arrays["likelihoods"],
            arrays["observed"],
            payload["payload_identity"],
            np.asarray(payload["loo_frequencies"], dtype=np.float32),
            positions=payload.get("positions"),
            search_alleles_reversed=payload.get("search_alleles_reversed", False),
        )


def _unwrap_likelihoods(likelihoods: Any) -> Any:
    """Unwrap nested channel/contamination LikelihoodView wrappers to the underlying coded or window source."""
    source = coded_source(likelihoods)
    while isinstance(source, LikelihoodView) and hasattr(source, "source"):
        source = coded_source(source.source)
    return source


def windowed_emissions(
    likelihoods: np.ndarray | WindowArray,
    observed: np.ndarray | WindowArray,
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
    parts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    sample_tile: int = 1,
    window_bytes: int = WINDOW_BYTES,
    columns: np.ndarray | None = None,
    window_index: np.ndarray | None = None,
    observe_reference: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather bounded whole-reference windows and use the one scientific emission formula. ``cohort`` float64[L, 3]
    the contig's cohort genotype frequencies: each gathered window is mixed at ``robustness_epsilon`` (mix_window).
    ``columns``: when ``likelihoods`` and ``observed`` are a resident copy, the contig column of each of its columns
    (the cohort is read at contig_columns(sites, columns)); None when ``sites`` are contig columns.
    ``window_index``: int64[B] parent reference window per bin (defaults to 0..B-1).

    Parts and storage windows never split the reference-window denominator. Windows preserve every bin's
    ascending site accumulation, including its last short bin. Arrays and storage
    readers exercise the same route in forced-route tests.
    """
    cohort_sites = contig_columns(sites, columns)
    start, stop, step = samples.indices(likelihoods.shape[0])
    if step != 1:
        raise InvariantError("painting requires contiguous sample batches")
    count = stop - start
    starts, stops = (bin_starts, bin_stops) if parts is None else parts[:2]
    states = alt_probability.shape[0] + 1
    raw = np.empty((count, states * states, len(starts)), dtype=np.float64)
    # A23-B4: zero-initialise boolean masks so n_bins == 0 or skipped sites never leak uninitialised memory.
    flags = np.zeros((count, len(sites)), dtype=np.bool_)
    informative = np.zeros_like(flags)
    if not len(bin_starts):
        return raw, flags, informative
    win_idx = (
        np.arange(len(bin_starts), dtype=np.int64)
        if window_index is None
        else np.asarray(window_index, dtype=np.int64)
    )
    w_starts = np.r_[window_bin_starts(win_idx), len(bin_starts)]
    n_wins = len(w_starts) - 1
    part_bins = np.arange(len(bin_starts), dtype=np.int64) if parts is None else np.asarray(parts[2], dtype=np.int64)
    windowed = isinstance(_unwrap_likelihoods(likelihoods), WindowArray)
    if windowed:
        # Flags are already a returned output. Fill them once before GL work so
        # a large mask chunk cannot evict the GL chunk between every site window.
        flag_sites = max(1, window_bytes)  # One byte per flag; keep its temporary within the existing workspace.
        for sample in range(count):
            for left in range(0, len(sites), flag_sites):
                right = min(len(sites), left + flag_sites)
                flags[sample, left:right] = gather_observed(
                    observed, sites[left:right], slice(start + sample, start + sample + 1)
                )[0]
        sample_windows = likelihoods.sample_tiles(samples, sample_tile)
    else:
        sample_windows = (
            slice(start + first, start + min(count, first + max(1, sample_tile)))
            for first in range(0, count, max(1, sample_tile))
        )
    for sample_window in sample_windows:
        first_sample, last_sample = sample_window.start - start, sample_window.stop - start
        max_sites_chunk = max(1, window_bytes // max(1, 25 * (last_sample - first_sample)))
        w_lo = 0
        while w_lo < n_wins:
            first_bin = int(w_starts[w_lo])
            w_hi = w_lo + 1
            while w_hi < n_wins:
                cand_last_bin = int(w_starts[w_hi + 1])
                if int(bin_stops[cand_last_bin - 1]) - int(bin_starts[first_bin]) > max_sites_chunk:
                    break
                w_hi += 1
            last_bin = int(w_starts[w_hi])
            left, right = int(bin_starts[first_bin]), int(bin_stops[last_bin - 1])
            first_part, last_part = (
                (first_bin, last_bin)
                if parts is None
                else (int(np.searchsorted(parts[2], first_bin)), int(np.searchsorted(parts[2], last_bin)))
            )
            selection = slice(start + first_sample, start + last_sample)
            if windowed:
                values = likelihoods.gather(selection, sites[left:right])
                seen = np.ascontiguousarray(flags[first_sample:last_sample, left:right])
            else:
                values, seen = gather_sites(likelihoods, observed, sites[left:right], selection)
            if observe_reference is not None and parts is None:
                # The corrected, unmixed observations are already resident. Let the reference
                # projection check selected markers before adding a genotype-independent redraw.
                observe_reference(values, seen, cohort_sites, bin_starts, bin_stops,
                                  first_bin, last_bin, selection.start, robustness_epsilon, allele_misread)
            background = background_likelihoods(values, gather_laws(cohort, cohort_sites[left:right], selection))
            values = mix_window(values, background, robustness_epsilon, allele_misread)
            # One kernel tempers the window into the batch's arrays: informative sites, the design
            # effect of each whole reference window and the parts' emissions, with no serial steps between them.
            tempered_into(
                values,
                seen,
                alt_probability,
                background_frequency,
                starts,
                stops,
                part_bins,
                bin_starts,
                win_idx,
                (first_part, last_part),
                (first_bin, last_bin),
                left,
                config,
                raw,
                flags,
                informative,
                first_sample,
                site_correlation=site_correlation,
            )
            w_lo = w_hi
    return raw, flags, informative


class _Progress:
    """Ephemeral painting progress records stored in a sibling ``.<tag>.partial`` container (A35-09).

    Mirrors ``stages.phase.records.PhaseMemo``: an interrupted painting resumes from its last published
    model/continuity/decode block, another derivation never reads it, and the main contig ``.ckpt`` is never
    permanently bloated with transient decode progress once ``remove()`` cleans up after final publication.
    """

    def __init__(self, file: CheckpointFile, identity: str, *, tag: str = "painting") -> None:
        self.identity = identity
        self.prefix = f"painting/progress/{identity[:16]}"
        self._source_file = file
        if hasattr(file, "path"):
            path = Path(file.path)
            self.file = CheckpointFile(
                path.with_name(f"{path.name}.{tag}.{identity[:16]}.partial"),
                kind="contig",
                name=getattr(file, "name", path.stem),
                nthreads=getattr(file, "nthreads", 1),
                clevel=FAST_CLEVEL,
            )
            self._owned = True
        else:
            self.file = file
            self._owned = False

    def load(self, key: str) -> Any | None:
        record = resume(self.file, f"{self.prefix}/{key}", self.identity)
        if record is None and self._owned and self._source_file.has(f"{self.prefix}/{key}"):
            # Backward compatibility: resume from legacy progress written inside the main contig file.
            record = resume(self._source_file, f"{self.prefix}/{key}", self.identity)
        return None if record is None else record.payload

    def save(self, key: str, payload: Any) -> None:
        publish(self.file, f"{self.prefix}/{key}", self.identity, payload)

    def remove(self) -> None:
        """Delete the ephemeral sibling partial container once the final scientific product is published."""
        if self._owned:
            from ...store.container import forget_index

            path = Path(self.file.path)
            path.unlink(missing_ok=True)
            path.with_name(path.name + ".lock").unlink(missing_ok=True)
            forget_index(self.file.path)


def _at_batch_boundary(builder: Callable[..., Any], batch: int, *args: Any, **kwargs: Any) -> Any:
    """A sample batch's emissions, after re-reading this task's CPU share (it grows into free CPUs and gives back
    when peers are short) and applying it to the Numba team of the batch's kernels."""
    from ...engine.cpu import claim_threads

    # A23-B2: if paint_chromosome widened the sample batch beyond initial `batch`, allow Numba to match it.
    width = batch
    if len(args) >= 4 and isinstance(args[3], slice) and hasattr(args[0], "shape"):
        start, stop, step = args[3].indices(args[0].shape[0])
        width = max(batch, len(range(start, stop, step)))
    claim_threads(max_threads=max(1, width))
    return builder(*args, **kwargs)
