"""Interpret the painting calibration's read-length grid and published read-library leaves for the report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ...contracts.payload import from_payload
from ...science.evidence.read_sharing import read_sharing
from ...science.painting.parameters import ReadStateParameters
from ...science.shared.reads import _bin_average_overlap, _correlation_curves, _two_means, length_grid
from ...store.store import CheckpointStore
from ..record_support import validated_contig


def read_state_parameters(manifest: Mapping[str, Any]) -> ReadStateParameters:
    return from_payload(ReadStateParameters, manifest["parameters"]["painting"]["read_state"])


def template_weights(parameters: ReadStateParameters, edges, pairs, bins):
    """The survival fit's configured lengths and their pair-weighted overlap with the measured lag bins."""
    grid = length_grid(parameters)
    overlap = _bin_average_overlap(grid, edges[:-1][bins], edges[1:][bins]) / grid
    return grid, pairs[bins, None] * overlap


def split_curves(depth, positions, memberships):
    """Measure each fixed library on its own canonical sample axis."""
    for members in memberships:
        yield read_sharing(depth[list(members)], positions)


def groups_from_read_setup(
    read_setup: Mapping[str, Any], *, leaf_sizes: Sequence[int] | None = None
) -> list[tuple[int, ...]]:
    """Read sample-index groups directly from ``read_setup['library']`` without re-running clustering (A23-S2)."""
    labels = np.asarray(read_setup["library"], dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError("read_setup['library'] must be 1-D")
    n = len(labels)
    if n == 0:
        groups: list[tuple[int, ...]] = []
    else:
        max_label = int(labels.max())
        if max_label >= n:
            raise ValueError("read_setup['library'] contains an empty library label")
        if max_label < 0:
            groups = []
        else:
            buckets: list[list[int]] = [[] for _ in range(max_label + 1)]
            for sample_idx, label in enumerate(labels.tolist()):
                if label >= 0:
                    buckets[label].append(sample_idx)
            if any(not bucket for bucket in buckets):
                raise ValueError("read_setup['library'] contains an empty library label")
            groups = [tuple(bucket) for bucket in buckets]
    if leaf_sizes is not None and [len(g) for g in groups] != list(map(int, leaf_sizes)):
        raise ValueError("published read-library sizes disagree with read_setup['library']")
    return groups


def read_setup_groups(
    store: CheckpointStore, manifest: Mapping[str, Any], contig: str
) -> list[tuple[int, ...]] | None:
    """Load published sample-index library groups directly from the contig's checked read_setup record."""
    from . import calibration_records

    contig = validated_contig(manifest, contig, "read library")
    setup = calibration_records.read_setup(store, manifest, contig)
    if setup is None or "library" not in setup:
        return None
    return groups_from_read_setup(setup)


def published_groups(
    depth,
    positions,
    leaf_sizes,
    parameters,
    *,
    read_setup: Mapping[str, Any] | None = None,
) -> list[tuple[int, ...]]:
    """Recover the published leaves in library_groups' depth-first order.

    When ``read_setup`` (carrying ``library``) is provided, reads memberships directly without re-running
    ``_correlation_curves`` and ``_two_means`` over full ``(N, L)`` depth arrays (A23-S2).
    """
    if read_setup is not None and "library" in read_setup:
        return groups_from_read_setup(read_setup, leaf_sizes=leaf_sizes)
    groups = []
    lags = tuple(parameters.library_lags_bp)

    def visit(members):
        if len(groups) >= len(leaf_sizes) or len(members) < leaf_sizes[len(groups)]:
            raise ValueError("published read-library sizes disagree with the evidence partition")
        if len(members) == leaf_sizes[len(groups)]:
            groups.append(tuple(map(int, members)))
            return
        labels = _two_means(_correlation_curves(depth[members], positions, lags), lags,
                            parameters.library_seed_lag_bp, parameters.library_iterations)
        if np.all(labels == labels[0]):
            raise ValueError("published read-library split has an empty child")
        visit(members[labels == 0])
        visit(members[labels == 1])

    visit(np.arange(len(depth)))
    if len(groups) != len(leaf_sizes):
        raise ValueError("published read-library leaf count disagrees with the evidence partition")
    return groups
